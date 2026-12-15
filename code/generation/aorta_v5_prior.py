'''Aorta prior on the endpoint-preserving 2 mm canonical grid.'''
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy.ndimage import find_objects

PRIOR_VERSION = "totalsegmentator-2.11.0-aorta-fast-on-E07-2mm-NCCT-v1"


def translated_affine(affine, offset):
    local = np.asarray(affine).copy()
    local[:3, 3] = (np.asarray(affine) @ np.asarray([*offset, 1.0]))[:3]
    return local


def load_resampled(image, shape, affine):
    data = image.get_fdata(dtype=np.float32, caching="unchanged") if hasattr(image, "get_fdata") else np.asarray(image, dtype=np.float32)
    source = nib.Nifti1Image(data, image.affine if hasattr(image, "affine") else affine)
    return np.asarray(resample_from_to(source, (tuple(shape), affine), order=1).dataobj, dtype=np.float32)


def build_prior(image, segment, device):
    canonical = nib.as_closest_canonical(image)
    spacing = np.asarray(canonical.header.get_zooms()[:3], dtype=np.float64)
    extents = (np.array(canonical.shape) - 1) * spacing
    shape = tuple(max(1, round(float(extent) / 2.0) + 1) for extent in extents)
    output_spacing = np.divide(extents, np.maximum(np.asarray(shape) - 1, 1))
    output_spacing = np.where(np.asarray(shape) > 1, output_spacing, spacing)
    affine = canonical.affine.copy()
    affine[:3, :3] = affine[:3, :3] / spacing * output_spacing
    plain = load_resampled(canonical, shape, affine)
    predicted = segment(nib.Nifti1Image(plain, affine), output=None, task="total", roi_subset=["aorta"],
                        fast=True, nr_thr_resamp=1, nr_thr_saving=1, device=device, quiet=True,
                        no_derived_masks=True)
    if predicted.shape != plain.shape or not np.allclose(predicted.affine, affine, atol=1e-4, rtol=0):
        raise ValueError("NCCT prior geometry mismatch")
    mask = np.asanyarray(predicted.dataobj) > 0
    if int(mask.sum()) < 32:
        raise ValueError(f"aortic prior is empty or too small ({int(mask.sum())} voxels)")
    occupied = find_objects(mask, max_label=1)[0]
    crop = tuple(slice(max(0, part.start - 16), min(size, part.stop + 16)) for part, size in zip(occupied, mask.shape))
    offset = tuple(part.start or 0 for part in crop)
    return plain[crop].copy(), mask[crop].copy(), translated_affine(affine, offset)


class SerialPool:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *_): return False
    @staticmethod
    def starmap(function, arguments): return [function(*argument) for argument in arguments]
