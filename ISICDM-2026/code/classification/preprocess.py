"""Exact E15 G1 physical preprocessing for a paired NCCT and sCTA."""
import numpy as np
import torch
from torch.nn import functional as F
from .settings import AIR, DHW, SPACING
from .views import as_slices


def flips_from_seed(seed):
    rng = np.random.default_rng(seed)
    return tuple(axis for axis in (-1, -2) if rng.random() < .5)


def image_effects(pair, rng, source_spacing_z, stress=None):
    """Acquisition PSF and HU perturbations on a fixed spatial grid."""
    thickness_selected = stress == 'thickness' or (stress is None and rng.random() < .35)
    if thickness_selected and pair.shape[2] > 2:
        target_spacing = 3.5 if stress else rng.uniform(2.4, 4.0)
        spacing_mm = max(float(target_spacing), source_spacing_z * 1.2)
        depth = max(2, round(pair.shape[2] * SPACING / spacing_mm))
        original = pair.shape[2:]
        pair = F.avg_pool3d(F.pad(pair, (0, 0, 0, 0, 1, 1), mode='replicate'), (3, 1, 1), stride=1)
        pair = F.interpolate(pair, size=(depth, *original[1:]), mode='trilinear', align_corners=False)
        pair = F.interpolate(pair, size=original, mode='trilinear', align_corners=False)
    blur_selected = stress == 'blur' or (stress is None and rng.random() < .25)
    if blur_selected and min(pair.shape[2:]) > 2:
        blurred = F.avg_pool3d(F.pad(pair, (1, 1, 1, 1, 1, 1), mode='replicate'), 3, stride=1)
        pair = torch.lerp(pair, blurred, .35 if stress else float(rng.uniform(.15, .45)))
    if stress == 'noise_gain':
        pair = pair * 1.07 + 45.
    elif stress is None and rng.random() < .60:
        pair = pair * float(rng.uniform(.90, 1.10)) + float(rng.uniform(-65, 65))
    if stress == 'noise_gain' or (stress is None and rng.random() < .45):
        generator = torch.Generator(device=pair.device).manual_seed(int(rng.integers(2**31)))
        scale = 22. if stress else float(rng.uniform(7, 30))
        correlated = torch.randn(pair[:, :1].shape, device=pair.device, generator=generator)
        independent = torch.randn(pair.shape, device=pair.device, generator=generator)
        pair = pair + scale * (.8 * correlated + .6 * independent)
    return pair


def prepare(raw, bounds, weights, device, spacing_z=SPACING, seed=None, flips=None, stress=None):
    """Apply physical effects to the valid crop before HU Delta and modality normalization."""
    pair = torch.as_tensor(raw, device=device, dtype=torch.float32).unsqueeze(0)
    axes = (() if seed is None else flips_from_seed(seed)) if flips is None else flips
    if seed is not None or stress is not None:
        rng = np.random.default_rng(seed if seed is not None else 0)
        rng.random(2)
        pair = image_effects(pair, rng, spacing_z, stress)
    n, s = pair[0].unbind(0)
    delta = ((s - n) / 2000.).clamp(-2., 2.)
    crop = as_slices(bounds)
    prepared = []
    for hu, high in ((n, 1000.), (s, 3000.)):
        clipped = hu.clamp(AIR, high)
        std, mean = torch.std_mean(clipped, correction=0)
        normal = (clipped - mean) / std.clamp_min(1e-6)
        full = normal.amin().expand(DHW).clone()
        full[crop] = normal
        prepared.append(full)
    padded_delta = delta.new_zeros(DHW)
    padded_delta[crop] = delta
    images = torch.stack((*prepared, padded_delta)).unsqueeze(1)
    region = torch.as_tensor(weights[0], device=device, dtype=torch.float32) if weights is not None else None
    if axes:
        images = torch.flip(images, axes)
        if region is not None:
            region = torch.flip(region, axes)
    return images, region
