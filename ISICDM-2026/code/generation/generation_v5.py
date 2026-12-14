"""Use E10's original V2/V4 and V5 inference kernels with content-bound priors."""
import os
from pathlib import Path
import tempfile
from importlib.metadata import version

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from .runtime import (GENERATION_ROOT, PACKAGE_ROOT, PRIOR_WEIGHTS, atomic_json,
                      checked_weights, drop, read_json, sha256)
from .aorta_v5 import RECIPE, Refiner, bounds, correct, features, native_from_checkpoint, patch_change, soft_prior
from .aorta_v5_prior import PRIOR_VERSION, SerialPool, build_prior, load_resampled
from .cta_data import LAS, SEED, axial_indices, compact_volume, load_volume
from .robust_cta import FORMAT, PRECISION
from .structure_cta import load_generator_weight as load_v4
from .train_cta import load_checkpoint, load_generator_weight as load_v2, setup_cuda
from .validate_cta import write_native_nifti

PROTOCOL = {
    "recipe": RECIPE, "precision": "bf16", "compact_batch_size": 96,
    "native_reconstruction_batch_size": 24, "channels_last_3d": True,
    "residual_projection": "upstream patch_change in native V4 HU, linear, half-to-even int16",
}


def native_ncct(source):
    las_volume, header = load_volume(source)
    original = nib.load(str(source), mmap=True)
    orientation = nib.orientations.ornt_transform(LAS, nib.orientations.io_orientation(original.affine))
    native = nib.orientations.apply_orientation(las_volume.transpose(2,1,0), orientation)
    image = nib.Nifti1Image(native, original.affine, header=original.header.copy())
    if image.shape != original.shape or not np.allclose(header.get_best_affine(), original.affine, atol=1e-5, rtol=0):
        raise ValueError(f"source LAS orientation mismatch: {source}")
    return las_volume, header, image


def array_bytes_hash(array, order="C"):
    import hashlib
    digest = hashlib.sha256()
    if order == "F" and array.ndim == 3:
        for start in range(0, array.shape[2], 24):
            slab = np.asfortranarray(array[:, :, start:start+24]).ravel(order="F")
            digest.update(slab.view(np.uint8))
    else:
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def atomic_npz(path, **arrays):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(temporary, **arrays)
    with temporary.open("rb") as stream:
        os.fdatasync(stream.fileno())
    os.replace(temporary, path)


def forms_match(left, right):
    for form in ("qform", "sform"):
        a, ca = getattr(left, f"get_{form}")(coded=True)
        b, cb = getattr(right, f"get_{form}")(coded=True)
        if ca != cb or (ca and not np.allclose(a, b, atol=1e-5, rtol=0)):
            return False
    return True


def verify_native(ncct, generated, kind="v5"):
    expected = "int16" if kind == "v5" else "float32"
    if (generated.shape != ncct.shape or not forms_match(ncct, generated)
            or not np.allclose(ncct.affine, generated.affine, atol=1e-5, rtol=0)
            or generated.get_data_dtype() != np.dtype(expected)):
        raise ValueError("output native geometry, qform, sform or HU dtype mismatch")
    data = generated.dataobj
    if (getattr(data, "slope", 1), getattr(data, "inter", 0)) != (1, 0):
        raise ValueError("output HU must use identity scaling")


class V5Pipeline:
    def __init__(self, device, declared=None, prior_dir=None, with_refiner=True):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("V5 requires BF16 PPU support")
        setup_cuda(SEED, device=self.device)
        names = ("v2", "v4", *PRIOR_WEIGHTS)
        if with_refiner:
            names += ("v5_refiner",)
        self.weights = checked_weights(names, declared)
        self.v2 = load_v2(self.weights["v2"]["path"], device=self.device)
        drop(self.weights["v2"]["path"])
        self.v4 = load_v4(self.weights["v4"]["path"], device=self.device)
        drop(self.weights["v4"]["path"])
        if with_refiner:
            state = load_checkpoint(self.weights["v5_refiner"]["path"])
            drop(self.weights["v5_refiner"]["path"])
            if state["recipe"] != RECIPE:
                raise ValueError("V5 refiner recipe mismatch")
            self.refiner = Refiner().to(self.device, memory_format=torch.channels_last_3d).eval()
            self.refiner.load_state_dict(state["model"], strict=True)
            self.gain = float(state["gain"])
            del state
        self.prior_dir = prior_dir
        self.segment = None
        self.tmp = None
        prior_weights = {
            key: {"path": Path(value["path"]).resolve().relative_to(PACKAGE_ROOT).as_posix(),
                  "size": Path(value["path"]).stat().st_size,
                  "sha256": value["sha256"]}
            for key, value in self.weights.items() if key in PRIOR_WEIGHTS
        }
        self.prior_identity = {"version": PRIOR_VERSION, "task": "total/aorta/fast",
                               "package_version": "2.11.0",
                               "code_sha256": sha256(GENERATION_ROOT / "aorta_v5_prior.py"),
                               "weights": prior_weights}

    def initialize_segmenter(self):
        if self.segment is not None:
            return
        if self.prior_dir is not None:
            self.prior_dir.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="aorta-seg-", dir=self.prior_dir.parent if self.prior_dir else None)
        os.environ["TOTALSEG_HOME_DIR"] = self.tmp.name
        weights_root = Path(self.weights["totalseg_fast"]["path"]).parents[3]
        if Path(self.weights["totalseg_crop"]["path"]).parents[3] != weights_root:
            raise ValueError("TotalSegmentator weight roots differ")
        os.environ["TOTALSEG_WEIGHTS_PATH"] = str(weights_root)
        if version("TotalSegmentator") != "2.11.0":
            raise RuntimeError("TotalSegmentator 2.11.0 required")
        from totalsegmentator.config import setup_nnunet, get_totalseg_dir
        home = get_totalseg_dir()
        home.mkdir(parents=True, exist_ok=True)
        atomic_json(home/"config.json", {"totalseg_id":"cta-e11", "send_usage_stats":False,
                                         "statistics_disclaimer_shown":True,"prediction_counter":0})
        setup_nnunet()
        from nnunetv2.utilities import utils as nnunet_utils
        from totalsegmentator.python_api import totalsegmentator
        from totalsegmentator import nnunet as totalseg_backend
        nnunet_utils.Pool = SerialPool
        original_predictor = totalseg_backend.nnUNetPredictor

        class SingleCasePredictor(original_predictor):
            initialized = {}

            def initialize_from_trained_model_folder(self, model_training_output_dir,
                                                     use_folds, checkpoint_name="checkpoint_final.pth"):
                folds = (use_folds,) if isinstance(use_folds,str) else tuple(use_folds or ())
                key = (str(model_training_output_dir),folds,checkpoint_name,str(self.device))
                fields = ("plans_manager","configuration_manager","list_of_parameters","network",
                          "dataset_json","trainer_name","allowed_mirroring_axes","label_manager")
                if key not in self.initialized:
                    super().initialize_from_trained_model_folder(model_training_output_dir,use_folds,checkpoint_name)
                    self.initialized[key] = {field:getattr(self,field) for field in fields}
                else:
                    self.__dict__.update(self.initialized[key])

            def predict_from_files(self, list_of_lists_or_source_folder,
                                   output_folder_or_list_of_truncated_output_files,
                                   save_probabilities=False, overwrite=True,
                                   num_processes_preprocessing=1, num_processes_segmentation_export=1,
                                   folder_with_segs_from_prev_stage=None, num_parts=1, part_id=0):
                if num_parts != 1 or part_id != 0:
                    raise ValueError("V5 TotalSegmentator predicts one case per call")
                return self.predict_from_files_sequential(
                    list_of_lists_or_source_folder, output_folder_or_list_of_truncated_output_files,
                    save_probabilities, overwrite, folder_with_segs_from_prev_stage)

        if not getattr(original_predictor, "e11_single_case", False):
            SingleCasePredictor.e11_single_case = True
            totalseg_backend.nnUNetPredictor = SingleCasePredictor
        self.segment = totalsegmentator

    def prior(self, source, image, source_record, case_id=None):
        if self.prior_dir is None:
            path = side = None
        else:
            case = case_id or source.name.removesuffix(".gz").removesuffix(".nii").removesuffix("_plain_0000")
            path = self.prior_dir / f"{case}.npz"
            side = path.with_suffix(".json")
        required = {"source": source_record, "segmentation": self.prior_identity}
        if side is not None and side.is_file():
            saved = read_json(side)
            if all(saved.get(key)==value for key,value in required.items()):
                prior = self.prior_dir.parent / saved["cache"]["path"]
                if prior.is_file() and sha256(prior) == saved["cache"]["sha256"]:
                    with np.load(prior, allow_pickle=False) as data:
                        return (data["plain"], data["mask"], data["affine"]), saved
        self.initialize_segmenter()
        plain,mask,affine = build_prior(image, self.segment, f"gpu:{self.device.index}")
        drop(self.weights["totalseg_fast"]["path"])
        drop(self.weights["totalseg_crop"]["path"])
        record = {**required, "hard_mask_sha256": array_bytes_hash(mask),
                  "prior_hu_sha256": array_bytes_hash(plain), "shape": list(mask.shape),
                  "affine": affine.tolist(), "mask_voxels": int(mask.sum())}
        if path is not None:
            atomic_npz(path, plain=plain, mask=mask, affine=affine)
            record["cache"] = {
                "path": path.resolve().relative_to(self.prior_dir.parent.resolve()).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
            atomic_json(side, record)
        return (plain, mask, affine), record

    @torch.inference_mode()
    def components(self, source, source_record, case_id=None, trace=None):
        las, header, image = native_ncct(source)
        (plain,mask,affine), prior = self.prior(source, image, source_record, case_id)
        compact = compact_volume(las, axial_indices(header,len(las)))
        v4 = native_from_checkpoint(self.v4, PRECISION, FORMAT, las, header, compact,
                                    device=self.device, canonical=False)
        local = None
        if mask.any():
            v4_roi = load_resampled(nib.as_closest_canonical(v4), mask.shape, affine)
            v2 = native_from_checkpoint(*self.v2, las, header, compact,
                                        device=self.device, canonical=False)
            v2_roi = load_resampled(nib.as_closest_canonical(v2), mask.shape, affine)
            if trace is not None:
                trace["v2_int16_sha256"] = array_bytes_hash(np.asanyarray(v2.dataobj), order="F")
            del v2
            distance = ndimage.distance_transform_edt(~mask)
            local = {"plain":plain, "mask":mask, "affine":affine, "base":v4_roi, "auxiliary":v2_roi,
                     "soft":soft_prior(distance), "near":(distance<=2.25), "anchors":np.argwhere(mask)}
        if trace is not None:
            trace["v4_int16_sha256"] = array_bytes_hash(np.asanyarray(v4.dataobj), order="F")
        if not forms_match(image, v4):
            raise ValueError(f"V4 reconstruction changed NIfTI forms for {source}")
        drop(source)
        return v4, local, prior

    def synthesis(self, base, local, gain=None, model=None):
        if local is not None:
            mask, affine = local["mask"], local["affine"]
            correction = correct(model if model is not None else self.refiner,
                                 inputs_for(local), device=self.device)
            box, patch_affine = bounds(mask.shape, affine, base.shape, base.affine)
            hu = np.asanyarray(base.dataobj)
            hu[box] = patch_change(hu[box], patch_affine, correction, affine,
                                   self.gain if gain is None else gain)
        return base

    def save(self, destination, base):
        write_native_nifti(destination, base)
        drop(destination)


def inputs_for(local):
    return features(*(local[name] for name in ("plain","base","auxiliary","soft")))
