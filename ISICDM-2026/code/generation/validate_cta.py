'''Frozen LAS to native-space image reconstruction.'''
from isal import igzip
import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from .cta_data import LAS, axial_indices


def native_hu_image(volume, header):
    affine = header.get_best_affine()
    orientation = nib.orientations.ornt_transform(LAS, nib.orientations.io_orientation(affine))
    native = nib.orientations.apply_orientation(volume.transpose(2, 1, 0), orientation)
    image = nib.Nifti1Image(native, affine, header=header)
    image.set_data_dtype(np.int16)
    image.header.set_slope_inter(1.0, 0.0)
    return image


def write_native_nifti(path, image):
    temp = path.with_suffix(".gz.tmp")
    with igzip.open(temp, "wb", compresslevel=1) as stream:
        image.to_file_map({"image": nib.FileHolder(fileobj=stream)})
    temp.replace(path)


def reconstruct_native(plain, compact, synthetic, header, batch):
    device = synthetic.device
    indices = axial_indices(header, len(plain))
    if len(indices) != len(synthetic):
        raise ValueError("Cached image depth differs from the source NIfTI")
    correction = synthetic - torch.tensor(np.asarray(compact), device=device, dtype=torch.float32)
    for start in range(0, len(plain), batch):
        end = min(start + batch, len(plain))
        position = np.arange(start, end)
        right = np.searchsorted(indices, position, side="right").clip(1, len(indices) - 1)
        left = right - 1
        weight = (position - indices[left]) / (indices[right] - indices[left])
        weight = torch.tensor(weight, device=device, dtype=torch.float32)[:, None, None]
        first = correction[torch.as_tensor(left, device=device)]
        second = correction[torch.as_tensor(right, device=device)]
        residual = first.lerp(second, weight)
        residual = F.interpolate(residual[:, None], size=plain.shape[1:], mode="bilinear", align_corners=False)[:, 0]
        original = torch.tensor(np.ascontiguousarray(plain[start:end]), device=device, dtype=torch.float32)
        output = (original + residual).round().clamp_(-32768, 32767)
        yield slice(start, end), original, output
