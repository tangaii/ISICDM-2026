"""Physical grid and reference ROIs for CTA synthesis evaluation."""
from pathlib import Path

from isal import igzip
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

def evaluation_grid(ncct: nib.Nifti1Image):
    canonical = nib.as_closest_canonical(ncct)
    spacing = tuple(float(value) for value in canonical.header.get_zooms()[:3])
    shape = tuple(max(1, int(round((size - 1) * step / 2.0)) + 1)
                  for size, step in zip(canonical.shape, spacing))
    output_spacing = tuple(
        float((source_size - 1) * source_spacing / (target_size - 1))
        if source_size > 1 and target_size > 1 else float(source_spacing)
        for source_size, source_spacing, target_size in zip(canonical.shape, spacing, shape)
    )
    affine = canonical.affine.copy()
    directions = canonical.affine[:3, :3] / np.asarray(spacing)[None, :]
    affine[:3, :3] = directions * np.asarray(output_spacing)[None, :]
    return canonical, shape, affine, output_spacing


def load_resampled(image: nib.Nifti1Image, grid_shape: tuple[int, ...],
                   grid_affine: np.ndarray, order: int) -> np.ndarray:
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    float_image = nib.Nifti1Image(data, image.affine)
    resampled = resample_from_to(float_image, (grid_shape, grid_affine), order=order)
    return np.asarray(resampled.dataobj, dtype=np.float32)


def roi_bbox(roi: np.ndarray, halo: int = 3) -> tuple[slice, slice, slice]:
    occupied = [np.flatnonzero(roi.any(axis=tuple(index for index in range(3) if index != axis)))
                for axis in range(3)]
    if any(len(axis_indices) == 0 for axis_indices in occupied):
        raise ValueError("empty fixed reference ROI")
    return tuple(slice(max(0, int(axis.min()) - halo),
                       min(roi.shape[axis_number], int(axis.max()) + halo + 1))
                 for axis_number, axis in enumerate(occupied))


def native_data(path):
    """Decode a complete NIfTI while preserving NIfTI scaling and geometry."""
    path = Path(path)
    opener = igzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as stream:
        image = nib.Nifti1Image.from_file_map({"image": nib.FileHolder(fileobj=stream)}, mmap=False)
        data = np.asanyarray(image.dataobj)
    return nib.Nifti1Image(data, image.affine, image.header)


def context_from_mask(ncct, cta, mask):
    """Return the CTA-derived fixed reference on the NCCT evaluation lattice."""
    target = nib.as_closest_canonical(cta)
    mask = nib.as_closest_canonical(mask)
    if mask.shape != target.shape or not np.allclose(mask.affine, target.affine, atol=1e-5, rtol=0):
        raise ValueError("reference mask and CTA geometries differ")
    _, shape, affine, spacing = evaluation_grid(ncct)
    roi_grid = load_resampled(mask, shape, affine, order=0) > 0.5
    box = roi_bbox(roi_grid, halo=3)
    local_affine = affine.copy()
    local_affine[:3, 3] = (affine @ np.asarray([*(part.start for part in box), 1.0]))[:3]
    roi = roi_grid[box].copy()
    return load_resampled(target, roi.shape, local_affine, order=1), roi, local_affine


def read_reference_context(path, ncct_path, cta_path, ncct, cta):
    """Read an explicitly supplied reference ROI and verify its binding to the paired data."""
    import json

    with np.load(path, allow_pickle=False) as saved:
        target, roi, local = (saved[k] for k in ("target", "roi", "local_affine"))
        if "signature" in saved.files:
            sources = json.loads(saved["signature"].item())[1]
            expected = [[p.stat().st_size, p.stat().st_mtime_ns] for p in (ncct_path, cta_path)]
            if [row[1:] for row in sources[:2]] != expected:
                raise ValueError("reference evaluation context was prepared for different source files")
    if roi.dtype != np.bool_ or roi.shape != target.shape or not roi.any():
        raise ValueError("invalid fixed reference ROI")
    _, _, affine, _ = evaluation_grid(ncct)
    if not np.allclose(local[:3, :3], affine[:3, :3], atol=1e-6, rtol=0):
        raise ValueError("reference ROI disagrees with the evaluation lattice")
    checked = load_resampled(nib.as_closest_canonical(cta), roi.shape, local, order=1)
    if not np.array_equal(target, checked):
        raise ValueError("reference ROI target does not match the supplied CTA")
    return checked, roi, local
