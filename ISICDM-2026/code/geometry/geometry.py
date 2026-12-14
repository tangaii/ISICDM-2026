"""Physical classifier crop and patch occupancy from NCCT priors."""
from __future__ import annotations

import hashlib

import nibabel as nib
import numpy as np
from scipy import ndimage

from classification.settings import DHW, GRID, PATCH, SPACING

MASK_PROTOCOL = 'v5-hard-prior-native-canonical-then-e09-1p5mm-center-mask-v1'
VIEW_PROTOCOL = 'e09-native-crop-then-resample-1p5mm-center-hu-f32-v2'
REGION_PROTOCOL = 'E10/E09 aligned 1.5mm DHW ROI + Euclidean 3–8mm shell inside valid crop'


def slices(bounds):
    return tuple(slice(lo, hi) for lo, hi in bounds)


def slice_bounds(parts):
    return [[part.start, part.stop] for part in parts]


def canonical_geometry(image):
    axes = nib.orientations.io_orientation(image.affine)
    ras = nib.orientations.axcodes2ornt(('R', 'A', 'S'))
    transform = nib.orientations.ornt_transform(axes, ras)
    order = np.argsort(transform[:, 0])
    return (tuple(int(image.shape[i]) for i in order),
            image.affine @ nib.orientations.inv_ornt_aff(transform, image.shape),
            tuple(float(image.header.get_zooms()[i]) for i in order))


def native_crop(shape_xyz, spacing_xyz):
    keep = [min(n, max(1, round(wanted * SPACING / step)))
            for n, wanted, step in zip(shape_xyz, DHW[::-1], spacing_xyz)]
    return tuple(slice((n - k) // 2, (n - k) // 2 + k) for n, k in zip(shape_xyz, keep))


def crop_geometry(shape_xyz, spacing_xyz):
    crop = native_crop(shape_xyz, spacing_xyz)
    shape = tuple(part.stop - part.start for part in crop)
    factors = tuple(step / SPACING for step in spacing_xyz)
    resampled = (tuple(max(1, round(n * f)) for n, f in zip(shape, factors))
                 if any(abs(f - 1) >= 1e-3 for f in factors) else shape)
    sizes = tuple(min(a, b) for a, b in zip(resampled[::-1], DHW))
    starts = tuple((a - k) // 2 for a, k in zip(resampled[::-1], sizes))
    trim = tuple(slice(start, start + k) for start, k in zip(starts, sizes))
    bounds = [[(a - k) // 2, (a - k) // 2 + k] for a, k in zip(DHW, sizes)]
    return crop, shape, resampled, trim, bounds


def same_native(a, b):
    return (a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-5, rtol=0)
            and np.allclose(a.header.get_zooms()[:3], b.header.get_zooms()[:3], atol=1e-6, rtol=0))


def image_forms_match(a, b):
    for getter in ('get_qform', 'get_sform'):
        transform_a, code_a = getattr(a, getter)(coded=True)
        transform_b, code_b = getattr(b, getter)(coded=True)
        if code_a != code_b or (code_a and not np.allclose(transform_a, transform_b, atol=1e-5, rtol=0)):
            return False
    return True


def project_prior(prior, prior_affine, shape, native_affine, spacing):
    """E10 two-stage nearest-neighbor projection restricted to its used native crop."""
    crop, cropped, resampled, trim, bounds = crop_geometry(shape, spacing)
    mapping = np.linalg.solve(prior_affine, native_affine)
    start = np.array([part.start for part in crop])
    on_native = ndimage.affine_transform(
        prior.astype(np.uint8, copy=False), mapping[:3, :3], mapping[:3, :3] @ start + mapping[:3, 3],
        output_shape=cropped, order=0, mode='constant', cval=0, prefilter=False)
    if cropped != resampled:
        on_native = ndimage.zoom(on_native, tuple(k / n for k, n in zip(resampled, cropped)),
                                 order=0, mode='nearest', prefilter=False)
    output = np.zeros(DHW, dtype=bool)
    output[slices(bounds)] = on_native.transpose(2, 1, 0)[trim]
    return output, bounds


def unpack_mask(path):
    with np.load(path, allow_pickle=False) as record:
        if tuple(record['shape']) != DHW:
            raise ValueError(f'mask has wrong shape at {path}')
        packed = record['packed']
        if packed.dtype != np.uint8 or packed.shape != (int(np.prod(DHW)) // 8,):
            raise ValueError(f'invalid packed bit layout at {path}')
    return np.unpackbits(packed).reshape(DHW).astype(bool), hashlib.sha256(packed).hexdigest()


def region_weights(mask, bounds):
    if mask.dtype != bool or mask.shape != DHW:
        raise ValueError('ROI must be an aligned bool classifier volume')
    valid = mask[slices(bounds)]
    if not valid.any() or int(valid.sum()) != int(mask.sum()):
        raise ValueError('ROI is empty or outside valid classifier crop')
    # In a neighborhood extending past 8 mm, the EDT equals the full cropped-grid EDT.
    roi = ndimage.find_objects(valid.astype(np.uint8), max_label=1)[0]
    margin = int(np.ceil(8 / SPACING))
    local = tuple(slice(max(0, part.start - margin), min(n, part.stop + margin))
                  for part, n in zip(roi, valid.shape))
    distance = ndimage.distance_transform_edt(~valid[local], sampling=(SPACING,) * 3)
    shell = np.zeros(DHW, dtype=bool)
    shell[slices(bounds)][local] = (distance >= 3) & (distance <= 8)
    if not shell.any():
        raise ValueError('peri-aorta shell is empty in the physical view')
    weights = []
    for region in (mask, shell):
        interleaved = tuple(v for n in GRID for v in (n, PATCH))
        weights.append(region.reshape(interleaved).mean(axis=(1, 3, 5), dtype=np.float32))
    return np.stack(weights), [int(mask.sum()), int(shell.sum())]

