"""Independent V5 + E16 G2 inference entry point.

The entry point accepts a flat directory of NCCT NIfTI files. It performs one
V5 synthesis per case and one forward pass through each of the five frozen
classification members. Case records are written atomically for resumption.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

import nibabel as nib
import numpy as np
from scipy.special import expit
import torch

from generation.generation_v5 import V5Pipeline, verify_native, array_bytes_hash
from generation import generation_v5 as generation_backend
from generation.runtime import atomic_json, sha256
from generation.cta_data import load_volume
from classification.views import physical_view, prepare_pair
from classification.preprocess import prepare as prepare_e15
from classification.rdelta_fusion import RDeltaFusion
from classification.delta_fusion import DeltaFusionClassifier
import geometry

CONFIG_PATH = PACKAGE_ROOT / "configs/final_system.json"
PROTOCOL_PATH = PACKAGE_ROOT / "configs/inference_protocol.json"
INPUT_SUFFIX = "_plain_0000.nii.gz"
THRESHOLD = 0.5
CASE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,96}")
_PRIOR_IDENTITY_CACHE = {}


def config_sha256(path=CONFIG_PATH):
    return sha256(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "predicted_label", "probability"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_config(path=CONFIG_PATH):
    path = Path(path).resolve(strict=True)
    cfg = read_json(path)
    frozen = read_json(CONFIG_PATH)
    if cfg.get("system") != frozen["system"] or cfg.get("status") not in ("FROZEN", "RETRAINED"):
        raise ValueError("select a frozen or retrained V5+E16 G2 configuration")
    if read_json(PROTOCOL_PATH).get("status") != "FROZEN":
        raise ValueError("inference protocol is not frozen")
    if cfg["status"] == "FROZEN" and cfg != frozen:
        raise ValueError("frozen configuration differs from the project copy")
    if cfg["status"] == "RETRAINED":
        # Only the eight trained weight identities may change in a retrained configuration.
        choices = {item["role"]: item for item in cfg["weights"]}
        expected = expected_all_weights(frozen)
        if len(choices) != len(cfg["weights"]) or choices.keys() != expected.keys():
            raise ValueError("retrained configuration has an incomplete weight set")
        for item in frozen["weights"]:
            candidate = choices[item["role"]]
            if item["role"].startswith("TotalSegmentator"):
                if candidate != item:
                    raise ValueError("retrained configuration changed segmentation weights")
            elif not Path(candidate["path"]).is_absolute() or candidate["sha256"] == item["sha256"]:
                raise ValueError("retrained model needs its own private weight file and checksum")
        invariants = {k: v for k, v in cfg.items() if k not in ("status", "weights")}
        if invariants != {k: v for k, v in frozen.items() if k not in ("status", "weights")}:
            raise ValueError("retrained configuration changed the inference protocol")
    return cfg, sha256(path)


class FixedIdentityError(ValueError):
    """A prediction artifact is bound to a different frozen model identity."""


class InvalidCompletedCase(ValueError):
    """A receipt is incomplete or fails its content and prediction checks."""


def expected_classifier_weights(config):
    roles = ("C-503", "C-1208", "C-2026", "R-503", "R-1208")
    entries = {item["role"]: item["sha256"] for item in config["weights"]}
    if set(entries).intersection(roles) != set(roles):
        raise FixedIdentityError("frozen config does not contain the five classifier weights")
    return {role: entries[role] for role in roles}


def fuse_logits(z_c, z_r):
    c_names = ("C-503", "C-1208", "C-2026")
    r_names = ("R-503", "R-1208")
    if set(z_c) != set(c_names) or set(z_r) != set(r_names):
        raise InvalidCompletedCase("classifier member set is incomplete or contains extra members")
    if not all(np.isfinite(np.float64(value)) for value in (*z_c.values(), *z_r.values())):
        raise InvalidCompletedCase("classifier member logit is nonfinite")
    p_c_members = {name: float(expit(np.float64(z_c[name]))) for name in c_names}
    p_r_members = {name: float(expit(np.float64(z_r[name]))) for name in r_names}
    p_c = float(np.mean(np.asarray([p_c_members[name] for name in c_names], dtype=np.float64)))
    p_r = float(np.mean(np.asarray([p_r_members[name] for name in r_names], dtype=np.float64)))
    p_final = float(np.float64(0.5) * np.float64(p_c) + np.float64(0.5) * np.float64(p_r))
    return {"p_c_members": p_c_members, "p_c": p_c,
            "p_r_members": p_r_members, "p_r": p_r,
            "p_final": p_final, "predicted_label": int(p_final >= THRESHOLD)}


def expected_all_weights(config):
    return {item["role"]: item["sha256"] for item in config["weights"]}


def expected_prior_segmentation(config):
    cache_key = json.dumps(config, sort_keys=True, separators=(",", ":"))
    cached = _PRIOR_IDENTITY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    weight_manifest = {item["role"]: item for item in config["weights"]}
    roles = {"totalseg_fast": "TotalSegmentator-297",
             "totalseg_crop": "TotalSegmentator-298"}
    expected_weights = {}
    for prior_role, config_role in roles.items():
        manifest_item = weight_manifest[config_role]
        runtime_path = PACKAGE_ROOT / manifest_item["path"]
        if (sha256(runtime_path) != manifest_item["sha256"]
                or runtime_path.stat().st_size != manifest_item["size"]):
            raise FixedIdentityError(f"{config_role} weight identity differs from config")
        expected_weights[prior_role] = {key: manifest_item[key] for key in ("path", "size", "sha256")}
    config_segmentation = config["generator"]["total_segmentator"]
    if (config_segmentation.get("task") != "total"
            or config_segmentation.get("roi_subset") != ["aorta"]
            or config_segmentation.get("fast") is not True):
        raise FixedIdentityError("frozen TotalSegmentator task differs from the aortic prior pipeline")
    expected = {
        "version": generation_backend.PRIOR_VERSION,
        "task": "total/aorta/fast",
        "package_version": config_segmentation["version"],
        "code_sha256": sha256(PACKAGE_ROOT / "code/generation/aorta_v5_prior.py"),
        "weights": expected_weights,
    }
    _PRIOR_IDENTITY_CACHE[cache_key] = expected
    return expected


def validate_prior_record(prior, case_id, expected, receipt_prior_sha256, config,
                          run_dir=None, allow_legacy=False):
    if not isinstance(prior, dict):
        raise InvalidCompletedCase(f"aortic prior record is missing for {case_id}")
    expected_source = {
        "filename": expected.get("filename", f"{case_id}{INPUT_SUFFIX}"),
        "size": expected["size"],
        "sha256": expected["sha256"],
    }
    if prior.get("source") != expected_source:
        raise InvalidCompletedCase(f"aortic prior input identity differs for {case_id}")
    segmentation = prior.get("segmentation")
    if not isinstance(segmentation, dict):
        raise InvalidCompletedCase(f"aortic prior model identity is missing for {case_id}")
    if segmentation != expected_prior_segmentation(config):
        raise FixedIdentityError(f"aortic prior model identity differs from frozen config for {case_id}")
    cache = prior.get("cache")
    if not isinstance(cache, dict):
        raise InvalidCompletedCase(f"aortic prior cache identity is missing for {case_id}")
    cache_path = cache.get("path")
    if cache_path != f"priors/{case_id}.npz":
        raise InvalidCompletedCase(f"aortic prior cache path differs for {case_id}")
    if (not isinstance(cache.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", cache["sha256"])
            or cache.get("sha256") != receipt_prior_sha256
            or not isinstance(cache.get("size"), int)
            or cache["size"] <= 0):
        raise InvalidCompletedCase(f"aortic prior cache checksum differs for {case_id}")
    for key in ("hard_mask_sha256", "prior_hu_sha256"):
        if not isinstance(prior.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", prior[key]):
            raise InvalidCompletedCase(f"aortic prior content identity is invalid for {case_id}")
    try:
        shape = prior["shape"]
        affine = np.asarray(prior["affine"], dtype=np.float64)
        mask_voxels = int(prior["mask_voxels"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise InvalidCompletedCase(f"aortic prior geometry is invalid for {case_id}") from error
    if (not isinstance(shape, list) or len(shape) != 3
            or any(not isinstance(value, int) or value <= 0 for value in shape)
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or mask_voxels < 32):
        raise InvalidCompletedCase(f"aortic prior geometry or mask is invalid for {case_id}")
    if run_dir is not None:
        cache_file = Path(run_dir) / cache_path
        if cache_file.is_file():
            if cache_file.stat().st_size != cache["size"] or sha256(cache_file) != cache["sha256"]:
                raise InvalidCompletedCase(f"aortic prior cache content differs for {case_id}")
            try:
                with np.load(cache_file, allow_pickle=False) as values:
                    plain = values["plain"]
                    mask = values["mask"]
                    cached_affine = values["affine"]
            except Exception as error:
                raise InvalidCompletedCase(f"aortic prior cache cannot be read for {case_id}") from error
            if (mask.dtype != np.bool_ or list(mask.shape) != shape
                    or int(mask.sum()) != mask_voxels
                    or array_bytes_hash(mask) != prior["hard_mask_sha256"]
                    or array_bytes_hash(plain) != prior["prior_hu_sha256"]
                    or not np.array_equal(np.asarray(cached_affine), affine)):
                raise InvalidCompletedCase(f"aortic prior cached arrays differ for {case_id}")
        elif not allow_legacy:
            raise InvalidCompletedCase(f"aortic prior cache is missing for {case_id}")


def same_prior_content(left, right):
    fields = ("source", "segmentation", "hard_mask_sha256", "prior_hu_sha256",
              "shape", "affine", "mask_voxels")
    return all(left.get(field) == right.get(field) for field in fields)


def source_snapshot_sha256():
    digest = hashlib.sha256()
    roots = ("generation", "classification", "geometry")
    code = PACKAGE_ROOT / "code"
    inference_modules = (
        "infer.py", "generation/aorta_v5.py", "generation/aorta_v5_prior.py",
        "generation/cta_data.py", "generation/cta_models.py", "generation/generation_v5.py",
        "generation/robust_cta.py", "generation/runtime.py", "generation/structure_cta.py",
        "generation/train_cta.py", "generation/validate_cta.py", "classification/delta_fusion.py",
        "classification/preprocess.py", "classification/rdelta_fusion.py", "classification/settings.py",
        "classification/views.py", "geometry/geometry.py",
    )
    files = sorted([code / name for name in inference_modules]
                   + list((code / "classification/flexi_ct").rglob("*.py"))
                   + [code / root / "__init__.py" for root in roots])
    for path in files:
        relative = path.relative_to(PACKAGE_ROOT).as_posix().encode()
        digest.update(relative)
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def validate_classifier_receipt(receipt, case_id, input_sha256, config_hash,
                                protocol_hash, config, allow_legacy=False):
    if receipt.get("case_id") != case_id or receipt.get("input_sha256") != input_sha256:
        raise FixedIdentityError(f"case or input identity mismatch for {case_id}")
    if receipt.get("config_sha256") != config_hash:
        raise FixedIdentityError(f"frozen config identity mismatch for {case_id}")
    receipt_protocol = receipt.get("protocol_sha256")
    if receipt_protocol != protocol_hash:
        if not (allow_legacy and receipt_protocol is None):
            raise FixedIdentityError(f"inference protocol identity mismatch for {case_id}")
    if receipt.get("status") != "COMPLETE" or receipt.get("generation_status") != "COMPLETE" \
            or receipt.get("classification_status") != "COMPLETE":
        raise InvalidCompletedCase(f"case is incomplete for {case_id}")
    if receipt.get("fallback_status") != "NONE":
        raise InvalidCompletedCase(f"unsupported fallback status for {case_id}")
    expected_weights = expected_classifier_weights(config)
    saved_weights = receipt.get("weight_sha256")
    if not isinstance(saved_weights, dict) or set(saved_weights) != set(expected_weights):
        raise InvalidCompletedCase(f"classifier weight identity set is incomplete for {case_id}")
    if saved_weights != expected_weights:
        raise FixedIdentityError(f"classifier weight SHA256 differs from frozen config for {case_id}")
    z_c, z_r = receipt.get("z_c"), receipt.get("z_r")
    if not isinstance(z_c, dict) or not isinstance(z_r, dict):
        raise InvalidCompletedCase(f"classifier logits are missing for {case_id}")
    fused = fuse_logits(z_c, z_r)
    for key in ("p_c_members", "p_r_members"):
        saved = receipt.get(key)
        if not isinstance(saved, dict) or set(saved) != set(fused[key]):
            raise InvalidCompletedCase(f"saved member probabilities are incomplete for {case_id}")
        for name, expected in fused[key].items():
            try:
                value = np.float64(saved[name])
            except (TypeError, ValueError, OverflowError) as error:
                raise InvalidCompletedCase(f"invalid saved probability for {case_id}/{name}") from error
            if not np.isfinite(value) or not 0 <= value <= 1 or float(value) != expected:
                raise InvalidCompletedCase(f"saved member probability differs from logit for {case_id}/{name}")
    for key in ("p_c", "p_r", "p_final"):
        try:
            value = np.float64(receipt[key])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise InvalidCompletedCase(f"missing or invalid {key} for {case_id}") from error
        if not np.isfinite(value) or float(value) != fused[key]:
            raise InvalidCompletedCase(f"saved {key} differs from fixed fusion for {case_id}")
    if receipt.get("threshold") != THRESHOLD:
        raise InvalidCompletedCase(f"saved threshold differs from 0.5 for {case_id}")
    if receipt.get("predicted_label") not in (0, 1) or receipt["predicted_label"] != fused["predicted_label"]:
        raise InvalidCompletedCase(f"saved class differs from the fixed threshold for {case_id}")
    return fused


def validate_completed_case(receipt, expected, run_dir, config, config_hash,
                            protocol_hash, generated_path=None, generated_sha256=None,
                            allow_legacy=False, code_hash=None):
    case_id = expected["case_id"]
    validate_classifier_receipt(receipt, case_id, expected["sha256"], config_hash,
                                protocol_hash, config, allow_legacy=allow_legacy)
    relative_path = f"scta/{case_id}_enhance.nii.gz"
    if receipt.get("scta_relative_path") != relative_path:
        raise InvalidCompletedCase(f"generated image path differs for {case_id}")
    digest = generated_sha256
    if generated_path is not None:
        generated_path = Path(generated_path)
        if not generated_path.is_file():
            raise InvalidCompletedCase(f"generated image is missing for {case_id}")
        digest = sha256(generated_path)
    if not digest or digest != receipt.get("scta_sha256"):
        raise InvalidCompletedCase(f"generated image SHA256 differs for {case_id}")
    if receipt.get("protocol_sha256") != protocol_hash:
        if not (allow_legacy and receipt.get("protocol_sha256") is None):
            raise FixedIdentityError(f"inference protocol identity mismatch for {case_id}")
    all_weights = receipt.get("model_weight_sha256")
    if all_weights is not None and all_weights != expected_all_weights(config):
        raise FixedIdentityError(f"full model weight identity mismatch for {case_id}")
    if all_weights is None and not allow_legacy:
        raise InvalidCompletedCase(f"full model weight identity is missing for {case_id}")
    receipt_code = receipt.get("source_snapshot_sha256")
    if code_hash is not None and receipt_code != code_hash:
        if not (allow_legacy and receipt_code is None):
            raise FixedIdentityError(f"source snapshot identity mismatch for {case_id}")
    prior = receipt.get("prior")
    validate_prior_record(prior, case_id, expected, receipt.get("prior_sha256"), config,
                          run_dir=run_dir, allow_legacy=allow_legacy)
    if generated_path is not None:
        source_path = Path(expected.get("path", ""))
        if source_path.is_file():
            try:
                verify_native(nib.load(str(source_path), mmap=True), nib.load(str(generated_path), mmap=True))
            except Exception as error:
                raise InvalidCompletedCase(f"generated image geometry differs for {case_id}") from error
    return True


def inspect_input(path):
    path = Path(path)
    if path.is_symlink() or not path.name.endswith((".nii", ".nii.gz")):
        raise ValueError(f"invalid NCCT input file: {path}")
    path = path.resolve(strict=True)
    case_id = path.name.removesuffix(".gz").removesuffix(".nii").removesuffix("_plain_0000")
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise ValueError(f"invalid case ID in input filename: {path.name}")
    digest = sha256(path)
    generation_backend.drop(path)
    image = nib.load(str(path), mmap=True)
    if not isinstance(image, nib.Nifti1Image):
        raise ValueError(f"expected a single-file NIfTI-1 volume: {path}")
    header = image.header
    if not np.isfinite(image.affine).all() or np.linalg.matrix_rank(image.affine[:3, :3]) != 3:
        raise ValueError(f"invalid spatial affine: {path}")
    shape = tuple(int(x) for x in image.shape)
    if len(shape) != 3 or any(x < 2 for x in shape):
        raise ValueError(f"input is not a 3D CT: {path}")
    slope = getattr(image.dataobj, "slope", 1.0)
    intercept = getattr(image.dataobj, "inter", 0.0)
    slope = 1.0 if slope is None else float(slope)
    intercept = 0.0 if intercept is None else float(intercept)
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope == 0:
        raise ValueError(f"invalid NIfTI scaling: {path}")
    stored_dtype = np.dtype(header.get_data_dtype())
    if stored_dtype.kind in "iu":
        hu_values_finite = True
        hu_finiteness_basis = "integer_voxels_and_finite_nifti_scaling"
    else:
        raw_hu, _ = load_volume(path)
        hu_values_finite = bool(np.isfinite(raw_hu).all())
        del raw_hu
        hu_finiteness_basis = "decoded_voxel_scan"
        if not hu_values_finite:
            raise ValueError(f"nonfinite HU values: {path}")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    return {
        "case_id": case_id,
        "filename": path.name,
        "path": str(path),
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": digest,
        "shape": list(shape),
        "affine": image.affine.tolist(),
        "qform": None if qform is None else qform.tolist(),
        "qform_code": int(qcode),
        "sform": None if sform is None else sform.tolist(),
        "sform_code": int(scode),
        "spacing": [float(x) for x in header.get_zooms()[:3]],
        "header_dtype": str(header.get_data_dtype()),
        "dataobj_dtype": str(getattr(image.dataobj, "dtype", header.get_data_dtype())),
        "slope": slope,
        "intercept": intercept,
        "hu_values_finite": hu_values_finite,
        "hu_finiteness_basis": hu_finiteness_basis,
    }


def discover_inputs(input_dir, case_list=None, formal=False):
    input_dir = Path(input_dir).resolve(strict=True)
    if case_list:
        listed = [line.strip() for line in Path(case_list).read_text().splitlines() if line.strip()]
        wanted = set(listed)
        if not wanted:
            raise ValueError("case list is empty")
        if not all(CASE_ID_PATTERN.fullmatch(case) for case in wanted):
            raise ValueError("case list contains an invalid ID")
        if len(listed) != len(wanted):
            raise ValueError("case list contains duplicate IDs")
        paths = [input_dir / f"{case}{INPUT_SUFFIX}" for case in sorted(wanted)]
        if any(not path.is_file() for path in paths):
            raise ValueError("case list has missing input files")
    else:
        patterns = (f"*{INPUT_SUFFIX}",) if formal else ("*.nii", "*.nii.gz")
        paths = sorted(path for pattern in patterns for path in input_dir.glob(pattern))
    if not paths:
        raise ValueError(f"no matching NCCT NIfTI files in {input_dir}")
    records = [inspect_input(path) for path in paths]
    if len({row["case_id"] for row in records}) != len(records):
        raise ValueError("duplicate case IDs")
    return sorted(records, key=lambda row: row["case_id"])


def declared_generation(config):
    roles = {"generator_v2": "v2", "generator_v4": "v4", "generator_v5_refiner": "v5_refiner",
             "TotalSegmentator-297": "totalseg_fast", "TotalSegmentator-298": "totalseg_crop"}
    return {roles[item["role"]]: {**item, "path": PACKAGE_ROOT / item["path"]}
            for item in config["weights"] if item["role"] in roles}


def load_classifier_models(device, config):
    models = {"system_c": [], "residual_aorta": []}
    manifest = {item["role"]: item for item in config["weights"]}
    for family, names in (("system_c", ("C-503", "C-1208", "C-2026")),
                          ("residual_aorta", ("R-503", "R-1208"))):
        for name in names:
            declared = manifest[name]
            path = PACKAGE_ROOT / declared["path"]
            digest = sha256(path)
            if path.stat().st_size != declared["size"] or digest != declared["sha256"]:
                raise ValueError(f"{name} weight identity differs from manifest")
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if family == "system_c":
                model = DeltaFusionClassifier(pretrained=False)
            else:
                if payload.get("config", {}).get("features") != ["aorta"]:
                    raise ValueError(f"{name} is missing the aortic residual branch")
                model = RDeltaFusion(["aorta"], pretrained=False)
            model.load_state_dict(payload["model"], strict=True)
            model.to(device).eval()
            del payload
            generation_backend.drop(path)
            models[family].append((name, model, digest))
    return models


def classifier_inputs(source, generated, prior_record, output_root, device):
    original = nib.load(str(source), mmap=True)
    synthetic = nib.load(str(generated), mmap=True)
    verify_native(original, synthetic)
    volumes = []
    bounds = None
    for image in (original, synthetic):
        ras = nib.as_closest_canonical(image)
        view, area = physical_view(ras.dataobj, ras.header.get_zooms()[:3])
        area = [list(pair) for pair in area]
        if bounds is not None and area != bounds:
            raise ValueError("NCCT and generated sCTA classifier crops differ")
        bounds = area
        volumes.append(view)
    crop = geometry.slices(bounds)
    raw = np.stack([volume[crop] for volume in volumes]).astype(np.float32, copy=False)
    cache = Path(output_root) / prior_record["cache"]["path"]
    if sha256(cache) != prior_record["cache"]["sha256"]:
        raise ValueError("aortic prior cache checksum differs")
    with np.load(cache, allow_pickle=False) as values:
        mask = values["mask"]
        affine = values["affine"]
    generation_backend.drop(cache)
    if mask.dtype != np.bool_ or mask.ndim != 3 or int(mask.sum()) != int(prior_record["mask_voxels"]):
        raise ValueError("aortic prior mask identity differs")
    if array_bytes_hash(mask) != prior_record["hard_mask_sha256"]:
        raise ValueError("aortic prior mask hash differs")
    canonical = nib.as_closest_canonical(original)
    projected, projected_bounds = geometry.project_prior(mask, affine, canonical.shape, canonical.affine,
                                                         canonical.header.get_zooms()[:3])
    if projected_bounds != bounds:
        raise ValueError("projected aortic prior is outside classifier crop")
    token_weights, occupancy = geometry.region_weights(projected, bounds)
    roi = token_weights[0]
    if not np.isfinite(roi).all() or float(roi.sum()) <= 0:
        raise ValueError("aortic prior has no effective classifier token")
    return volumes[0], volumes[1], bounds, raw, roi, token_weights, occupancy


def classify(source, generated, prior_record, output_root, models, device, forward_counter=None):
    ncct_view, scta_view, bounds, raw, roi, token_weights, occupancy = classifier_inputs(
        source, generated, prior_record, output_root, device)
    # E10 System C exact paired preprocessing produces [3, 1, D, H, W].
    global_inputs = prepare_pair(ncct_view, scta_view, bounds, device, seed=None,
                                 source_spacing_z=float(nib.load(str(source), mmap=True).header.get_zooms()[2]))
    ncct_global, scta_global, delta_global = global_inputs.unbind(0)
    z_c = {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for name, model, _ in models["system_c"]:
            value = model(ncct_global[None], scta_global[None], delta_global[None])
            z_c[name] = float(value.float().item())
            if forward_counter is not None:
                forward_counter[0] += 1
    # E15 G1 exact preprocessing uses the same raw pair and physical bounds.
    prepare_weights = np.stack((roi, np.zeros_like(roi)))
    local_inputs, _ = prepare_e15(raw, bounds, prepare_weights, device)
    ncct_local, scta_local, delta_local = local_inputs.unbind(0)
    roi_tensor = torch.as_tensor(roi, device=device, dtype=torch.float32)[None]
    z_r = {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for name, model, _ in models["residual_aorta"]:
            evidence = model.evidence(ncct_local[None], scta_local[None], delta_local[None], roi_tensor)
            full, _, _, _ = model.logits(evidence, dropout=False)
            z_r[name] = float(full.float().item())
            if forward_counter is not None:
                forward_counter[0] += 1
    return {"z_c": z_c, "z_r": z_r, **fuse_logits(z_c, z_r),
            "roi_occupancy": occupancy, "classifier_bounds": bounds}


def process_case(record, pipeline, models, output_root, config, config_hash,
                 protocol_hash, code_hash, device, trace_components=False):
    case_id = record["case_id"]
    case_dir = Path(output_root) / "cases"
    scta_dir = Path(output_root) / "scta"
    prior_dir = Path(output_root) / "priors"
    case_dir.mkdir(parents=True, exist_ok=True)
    scta_dir.mkdir(parents=True, exist_ok=True)
    prior_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = case_dir / f"{case_id}.json"
    generation_receipt_path = case_dir / f"{case_id}.generation.json"
    destination = scta_dir / f"{case_id}_enhance.nii.gz"
    source = Path(record["path"])
    source_record = {"filename": source.name, "size": record["size"], "sha256": record["sha256"]}
    started = time.monotonic()
    prior = None
    generated_sha = None
    generation_reused = False
    generation = read_json(generation_receipt_path) if generation_receipt_path.is_file() else None
    trace_ready = not trace_components or (
        generation is not None and isinstance(generation.get("component_hashes"), dict)
        and set(generation["component_hashes"]) == {"v2_int16_sha256", "v4_int16_sha256"}
    )
    saved = read_json(receipt_path) if receipt_path.is_file() else None
    if saved is not None and destination.is_file():
        try:
            validate_completed_case(saved, record, output_root, config, config_hash,
                                    protocol_hash, generated_path=destination, code_hash=code_hash)
            if trace_ready:
                return saved, {"new_member_forwards": 0, "reused_member_predictions": 5}
        except FixedIdentityError:
            raise
        except InvalidCompletedCase:
            pass
    if generation is not None and generation.get("status") == "COMPLETE":
        if generation.get("config_sha256") != config_hash:
            raise FixedIdentityError(f"frozen config identity mismatch in generation receipt for {case_id}")
        if generation.get("protocol_sha256") not in (protocol_hash, None):
            raise FixedIdentityError(f"inference protocol identity mismatch in generation receipt for {case_id}")
        if generation.get("input_sha256") != record["sha256"]:
            raise FixedIdentityError(f"input identity mismatch in generation receipt for {case_id}")
        relative = f"scta/{case_id}_enhance.nii.gz"
        candidate_sha = sha256(destination) if destination.is_file() else None
        generation_weights = generation.get("model_weight_sha256")
        if generation_weights is not None and generation_weights != expected_all_weights(config):
            raise FixedIdentityError(f"model weight identity mismatch in generation receipt for {case_id}")
        if (trace_ready and generation.get("case_id") == case_id
                and generation.get("protocol_sha256") == protocol_hash
                and generation.get("source_snapshot_sha256") == code_hash
                and generation_weights == expected_all_weights(config)
                and generation.get("scta_relative_path") == relative
                and candidate_sha == generation.get("scta_sha256")):
            try:
                verify_native(nib.load(str(source), mmap=True), nib.load(str(destination), mmap=True))
                prior = generation.get("prior")
                try:
                    validate_prior_record(prior, case_id, record,
                                          prior.get("cache", {}).get("sha256") if isinstance(prior, dict) else None,
                                          config)
                except InvalidCompletedCase:
                    prior = None
                    raise
                generated_sha = candidate_sha
                generation_reused = True
            except FixedIdentityError:
                raise
            except InvalidCompletedCase:
                raise
            except Exception:
                generation_reused = False
                generated_sha = None
                prior = None
    if saved is not None and generation_reused:
        try:
            validate_completed_case(saved, record, output_root, config, config_hash,
                                    protocol_hash, generated_path=destination, code_hash=code_hash)
            return saved, {"new_member_forwards": 0, "reused_member_predictions": 5}
        except FixedIdentityError:
            raise
        except InvalidCompletedCase:
            pass
    if generation_reused and prior is not None:
        cache = Path(output_root) / prior.get("cache", {}).get("path", "")
        cache_valid = (cache.is_file()
                       and sha256(cache) == prior.get("cache", {}).get("sha256"))
        if not cache_valid:
            previous_prior = prior
            _, _, native = generation_backend.native_ncct(source)
            (_, _, _), prior = pipeline.prior(source, native, source_record, case_id=case_id)
            del native
            validate_prior_record(prior, case_id, record, prior.get("cache", {}).get("sha256"), config,
                                  run_dir=output_root)
            if not same_prior_content(previous_prior, prior):
                raise FixedIdentityError(f"regenerated aortic prior differs from its saved identity for {case_id}")
            generation["prior"] = prior
            atomic_json(generation_receipt_path, generation)
    if not generation_reused:
        generation_error = None
        for attempt in range(3):
            try:
                components = {} if trace_components else None
                base, local, prior = pipeline.components(source, source_record, case_id=case_id, trace=components)
                validate_prior_record(prior, case_id, record,
                                      prior.get("cache", {}).get("sha256") if isinstance(prior, dict) else None,
                                      config, run_dir=output_root)
                if local is None or int(prior.get("mask_voxels", 0)) < 32 or not prior.get("cache"):
                    raise RuntimeError("BLOCKED: aortic prior is empty or unavailable")
                temporary = scta_dir / f".{case_id}.{os.getpid()}.tmp.nii.gz"
                try:
                    pipeline.save(temporary, pipeline.synthesis(base, local))
                    verify_native(nib.load(str(source), mmap=True), nib.load(str(temporary), mmap=True))
                    generated_sha = sha256(temporary)
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
                atomic_json(generation_receipt_path, {
                    "status":"COMPLETE", "case_id":case_id, "input_sha256":record["sha256"],
                    "config_sha256":config_hash, "scta_sha256":generated_sha,
                    "protocol_sha256":protocol_hash, "source_snapshot_sha256":code_hash,
                    "model_weight_sha256":expected_all_weights(config),
                    "scta_relative_path":destination.relative_to(output_root).as_posix(), "prior":prior,
                    "component_hashes": components,
                })
                break
            except FixedIdentityError:
                raise
            except Exception as error:
                generation_error = error
                if attempt < 2:
                    time.sleep(1.0)
                else:
                    atomic_json(receipt_path, {"status":"BLOCKED", "case_id":case_id,
                                               "input_sha256":record["sha256"], "config_sha256":config_hash,
                                               "generation_status":"BLOCKED", "classification_status":"SKIPPED",
                                               "error":repr(error), "generation_attempts":attempt+1})
                    raise
        if generation_error is not None and generated_sha is None:
            raise generation_error
    last_error = None
    member_forward_counter = [0]
    for attempt in range(3):
        try:
            result = classify(source, destination, prior, output_root, models, device,
                              forward_counter=member_forward_counter)
            all_weight_hashes = expected_all_weights(config)
            record_out = {
                "status":"COMPLETE", "case_id":case_id, "input_sha256":record["sha256"],
                "scta_sha256":generated_sha, "prior_sha256":prior["cache"]["sha256"],
                "config_sha256":config_hash, "protocol_sha256":protocol_hash,
                "source_snapshot_sha256":code_hash, "model_weight_sha256":all_weight_hashes,
                "generation_status":"COMPLETE",
                "classification_status":"COMPLETE", "fallback_status":"NONE",
                "generation_reused_on_resume":generation_reused,
                "classification_attempts":attempt+1, "elapsed_seconds":time.monotonic()-started,
                "member_forwards_this_case":member_forward_counter[0],
                "scta_relative_path":destination.relative_to(output_root).as_posix(), "prior":prior, **result,
                "threshold":THRESHOLD,
                "weight_sha256":{name:digest for family in models.values() for name,_,digest in family},
            }
            validate_completed_case(record_out, record, output_root, config, config_hash,
                                    protocol_hash, generated_path=destination, code_hash=code_hash)
            atomic_json(receipt_path, record_out)
            return record_out, {
                "new_member_forwards": member_forward_counter[0],
                "reused_member_predictions": 0,
            }
        except FixedIdentityError:
            raise
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(1.0)
            else:
                atomic_json(receipt_path, {"status":"BLOCKED", "case_id":case_id,
                                           "input_sha256":record["sha256"], "config_sha256":config_hash,
                                           "generation_status":"COMPLETE", "classification_status":"BLOCKED",
                                           "error":repr(error), "classification_attempts":attempt+1,
                                           "scta_sha256":generated_sha})
                raise
    raise last_error


def write_summary(records, output_root, shard_id=None, new_member_forwards=0,
                  reused_member_predictions=0, config_hash=None, protocol_hash=None,
                  code_hash=None):
    ordered = sorted(records, key=lambda row: row["case_id"])
    final_member_predictions = len(ordered) * 5
    new_member_predictions = final_member_predictions - reused_member_predictions
    if (new_member_forwards < 0 or reused_member_predictions < 0
            or new_member_predictions < 0 or new_member_forwards < new_member_predictions):
        raise ValueError("member prediction accounting is inconsistent")
    rows=[]
    for record in ordered:
        rows.append({"case_id":record["case_id"],"predicted_label":record["predicted_label"],"probability":format(record["p_final"],'.17g')})
    output_root = Path(output_root)
    if shard_id:
        summary_path = output_root / "shards" / f"{shard_id}_summary.json"
        prediction_path = output_root / "shards" / f"{shard_id}_predictions.csv"
    else:
        summary_path = output_root / "run_summary.json"
        prediction_path = output_root / "predictions.csv"
    atomic_csv(prediction_path, rows)
    atomic_json(summary_path, {
        "status":"COMPLETE", "shard_id":shard_id, "cases":len(ordered),
        "completed_case_ids":[record["case_id"] for record in ordered],
        "final_member_predictions":final_member_predictions,
        "new_member_forwards":new_member_forwards,
        "reused_member_predictions":reused_member_predictions,
        "new_member_predictions":new_member_predictions,
        "config_sha256":config_hash, "protocol_sha256":protocol_hash,
        "source_snapshot_sha256":code_hash,
    })


def formal_inputs(records, manifest_path, config_hash, protocol_hash):
    if manifest_path is None:
        raise ValueError("formal mode requires an external frozen input manifest")
    frozen = read_json(manifest_path)
    if (frozen.get("status") != "FROZEN_AUTHORIZED_TEST80"
            or frozen.get("config_sha256") != config_hash
            or frozen.get("protocol_sha256") != protocol_hash):
        raise ValueError("manifest is not bound to the frozen inference protocol")
    approved = {row["case_id"]: row for row in frozen["records"]}
    if len(approved) != 80 or len(frozen["records"]) != 80:
        raise ValueError("formal input manifest needs 80 unique cases")

    def identity(row):
        return {k: v for k, v in row.items() if k not in ("path", "mtime_ns", "filename")}

    if any(case["case_id"] not in approved or identity(case) != identity(approved[case["case_id"]])
           for case in records):
        raise ValueError("input identity differs from the formal manifest")
    if {r["case_id"] for r in records} != set(approved):
        raise ValueError("the formal input directory must contain the complete frozen queue")


def run(args):
    cfg, config_hash = load_config(args.config)
    protocol_hash = sha256(PROTOCOL_PATH)
    code_hash = source_snapshot_sha256()
    if args.formal:
        if cfg["status"] != "FROZEN" or args.input_file or args.case_list:
            raise ValueError("formal inference requires the original weights and complete input directory")
    records = ([inspect_input(args.input_file)] if args.input_file else
               discover_inputs(args.input_dir, args.case_list, formal=args.formal))
    if args.formal:
        formal_inputs(records, args.input_manifest, config_hash, protocol_hash)
    if not 0 <= args.shard < args.shards <= len(records):
        raise ValueError("shard indices must partition the nonempty input queue")
    shard_id = f"gpu{args.shard}" if args.shards > 1 else None
    records = records[args.shard::args.shards]
    output_root = args.output_dir.resolve()
    for row in records:
        if output_root == Path(row["path"]).parent:
            raise ValueError("use an output directory distinct from the input directory")
    output_root.mkdir(parents=True, exist_ok=True)
    locks = output_root / "locks"
    locks.mkdir(exist_ok=True)
    portable_records = [{k: v for k, v in row.items() if k not in ("path", "mtime_ns")} for row in records]
    atomic_json(output_root / f"input_records_{shard_id or 'single'}.json",
                {"status": "FROZEN_QUEUE", "config_sha256": config_hash, "records": portable_records})
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("V5 inference requires a BF16-compatible CUDA or PPU device")
    torch.cuda.set_device(device)
    pipeline = V5Pipeline(device, declared_generation(cfg), prior_dir=output_root / "priors")
    models = load_classifier_models(device, cfg)
    output = []
    new_member_forwards = 0
    reused_member_predictions = 0
    for index, record in enumerate(records, 1):
        case_id = record["case_id"]
        print(json.dumps({"stage": "case_start", "index": index, "total": len(records)}), flush=True)
        with (locks / f"{case_id}.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result, counts = process_case(record, pipeline, models, output_root, cfg, config_hash,
                                          protocol_hash, code_hash, device, args.trace_components)
        output.append(result)
        new_member_forwards += counts["new_member_forwards"]
        reused_member_predictions += counts["reused_member_predictions"]
        print(json.dumps({"stage": "case_complete", "index": index, "seconds": result["elapsed_seconds"]}),
              flush=True)
    write_summary(output, output_root, shard_id=shard_id, new_member_forwards=new_member_forwards,
                  reused_member_predictions=reused_member_predictions, config_hash=config_hash,
                  protocol_hash=protocol_hash, code_hash=code_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path)
    inputs.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--case-list", type=Path, help="Private ID list for named NCCT files")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--trace-components", action="store_true", help="Record native V2 and V4 voxel hashes")
    args = parser.parse_args()
    if args.case_list and args.input_file:
        parser.error("--case-list needs --input-dir")
    if args.input_manifest and not args.formal:
        parser.error("--input-manifest needs --formal")
    run(args)


if __name__=='__main__': main()
