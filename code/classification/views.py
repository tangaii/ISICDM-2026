"""E05 physical center crop with aligned, unnormalized float32 HU inputs."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom
import torch
from torch.nn import functional as F

DHW = (224, 160, 160)
SPACING = 1.5
VERSION = "e09-native-crop-then-resample-1p5mm-center-hu-f32-v2"
AIR = -1000.0


def native_crop(shape, spacing):
    sizes = [min(n, max(1, round(wanted * SPACING / step)))
             for n, wanted, step in zip(shape, DHW[::-1], spacing)]
    return tuple(slice((n - k) // 2, (n - k) // 2 + k) for n, k in zip(shape, sizes))


def physical_view(volume_xyz, spacing, cropped=False):
    crop = volume_xyz if cropped else volume_xyz[native_crop(volume_xyz.shape, spacing)]
    crop = np.asarray(crop, dtype=np.float32)
    factors = tuple(float(step) / SPACING for step in spacing)
    if any(abs(factor - 1.0) >= 1e-3 for factor in factors):
        # A rough/submillimetre source can have just one voxel along an axis.
        size = tuple(max(1, round(n * step)) for n, step in zip(crop.shape, factors))
        crop = zoom(crop, tuple(k / n for k, n in zip(size, crop.shape)),
                    order=1, mode="nearest", prefilter=False)
    crop = crop.transpose(2, 1, 0)
    sizes = tuple(min(a, b) for a, b in zip(crop.shape, DHW))
    starts = tuple((a - k) // 2 for a, k in zip(crop.shape, sizes))
    bounds = tuple(((a - k) // 2, (a - k) // 2 + k) for a, k in zip(DHW, sizes))
    result = np.full(DHW, AIR, dtype=np.float32)
    result[as_slices(bounds)] = crop[tuple(slice(s, s + k) for s, k in zip(starts, sizes))]
    if not np.isfinite(result).all():
        raise ValueError("nonfinite classifier HU")
    return result, bounds


def as_slices(bounds):
    return tuple(slice(a, b) for a, b in bounds)


def save_view(path: Path, data: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(temporary, data, allow_pickle=False)
    os.replace(temporary, path)


def pair_augment(pair, rng: np.random.Generator, device, source_spacing_z):
    # Inputs contain valid voxels only. Their padding is reconstructed after augmentation.
    for axis in (-1, -2):
        if rng.random() < 0.5:
            pair = torch.flip(pair, (axis,))
    if rng.random() < 0.35 and pair.shape[2] > 2:
        spacing_mm = max(float(rng.uniform(2.4, 4.0)), source_spacing_z * 1.2)
        depth = max(2, round(pair.shape[2] * SPACING / spacing_mm))
        pair = F.avg_pool3d(F.pad(pair, (0, 0, 0, 0, 1, 1), mode="replicate"),
                            kernel_size=(3, 1, 1), stride=1)
        original_size = pair.shape[2:]
        pair = F.interpolate(pair, size=(depth, *original_size[1:]),
                             mode="trilinear", align_corners=False)
        pair = F.interpolate(pair, size=original_size, mode="trilinear", align_corners=False)
    if rng.random() < 0.25 and min(pair.shape[2:]) > 2:
        blurred = F.avg_pool3d(F.pad(pair, (1, 1, 1, 1, 1, 1), mode="replicate"), 3, stride=1)
        pair = torch.lerp(pair, blurred, float(rng.uniform(0.15, 0.45)))
    if rng.random() < 0.60:
        pair = pair * float(rng.uniform(0.90, 1.10)) + float(rng.uniform(-65, 65))
    if rng.random() < 0.45:
        noise_rng = torch.Generator(device=device).manual_seed(int(rng.integers(2**31)))
        scale = float(rng.uniform(7, 30))
        correlated = torch.randn(pair[:, :1].shape, device=device, generator=noise_rng)
        independent = torch.randn(pair.shape, device=device, generator=noise_rng)
        pair = pair + scale * (0.8 * correlated + 0.6 * independent)
    return pair


def prepare_pair(ncct, scta, bounds, device, seed=None, source_spacing_z=SPACING):
    selected = as_slices(bounds)
    native_pair = np.stack((ncct[selected], scta[selected]))
    pair = torch.from_numpy(native_pair).unsqueeze(0).to(device=device, dtype=torch.float32)
    if seed is not None:
        pair = pair_augment(pair, np.random.default_rng(seed), device, source_spacing_z)
    n, s = pair[0].unbind(0)
    delta = ((s - n) / 2000.0).clamp(-2.0, 2.0)
    pad = tuple(v for (start, end), size in reversed(list(zip(bounds, DHW)))
                for v in (start, size - end))
    normalized = []
    for hu, high in ((n, 1000.0), (s, 3000.0)):
        clipped = hu.clamp(AIR, high)
        std, mean = torch.std_mean(clipped, correction=0)
        scaled = (clipped - mean) / std.clamp_min(1e-6)
        # E05 fills outside the physical crop with its minimum normalized HU.
        scaled = F.pad(scaled, pad, value=float(scaled.amin().detach()))
        normalized.append(scaled)
    return torch.stack((*normalized, F.pad(delta, pad, value=0.0))).unsqueeze(1)
