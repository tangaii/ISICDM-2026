'''Aortic 3D dilated residual refiner, training samples and loss.'''
from itertools import groupby

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .aorta_v5_prior import translated_affine
from .cta_data import SEED
from .train_cta import DEVICE, synthesize_grid
from .validate_cta import native_hu_image, reconstruct_native

PATCH = (32, 32, 40)
RECIPE = "aorta-v5-residual-3d-2mm-v1"
SCALES = (0.5, 1.0, 1.5)


def array_from_grid(source, source_affine, shape, affine):
    transform = np.linalg.solve(source_affine, affine)
    return ndimage.affine_transform(source, transform[:3, :3], transform[:3, 3], output_shape=tuple(shape),
                                    output=np.float32, order=1, mode="constant", cval=0, prefilter=False)


def bounds(roi_shape, roi_affine, native_shape, native_affine):
    transform = np.linalg.solve(native_affine, roi_affine)
    ends = nib.affines.apply_affine(transform, np.array(np.meshgrid(
        *[(0, size - 1) for size in roi_shape], indexing="ij")).reshape(3, -1).T)
    start = np.maximum(np.floor(ends.min(axis=0)).astype(int) - 2, 0)
    stop = np.minimum(np.ceil(ends.max(axis=0)).astype(int) + 3, native_shape)
    return tuple(slice(a, b) for a, b in zip(start, stop)), translated_affine(native_affine, start)


def patch_change(old, old_affine, correction, correction_affine, scale):
    delta = array_from_grid(correction, correction_affine, old.shape, old_affine)
    new = np.clip(np.rint(old.astype(np.float32) + np.float32(scale) * delta), -32768, 32767).astype(np.int16)
    return new


def native_from_checkpoint(model, precision, fmt, original, header, compact, *,
                           device=DEVICE, canonical=True, batch=96, native_batch=24):
    synthetic = synthesize_grid(model, compact, precision, fmt, batch, device=device)
    image = np.empty(original.shape, dtype=np.int16)
    for slab, _, predicted in reconstruct_native(original, compact, synthetic, header, native_batch):
        image[slab] = predicted.short().cpu().numpy()
    native = native_hu_image(image, header)
    return nib.as_closest_canonical(native) if canonical else native


def soft_prior(distance):
    return np.clip(1 - distance / 6, 0, 1).astype(np.float32)


def features(plain, base, auxiliary, soft):
    return np.stack((np.clip(plain, -1000, 1500) / 400, np.clip(base, -1000, 1500) / 400,
                     np.clip(auxiliary - base, -600, 600) / 400, soft)).astype(np.float32)


class PatchDataset(Dataset):
    def __init__(self, paths, per_case):
        self.paths = []
        self.empty_priors = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                (self.empty_priors if bool(data["empty"]) else self.paths).append(path)
        if not self.paths:
            raise ValueError("All training NCCT priors are empty")
        self.per_case = per_case

    def __len__(self):
        return len(self.paths) * self.per_case

    def __getitems__(self, indices):
        samples = []
        for case, group in groupby(indices, key=lambda index: index // self.per_case):
            with np.load(self.paths[case], allow_pickle=False) as disk:
                data = {key: disk[key] for key in ("anchors", "inputs", "base", "target", "near")}
            samples.extend(self.draw_patch(data) for _ in group)
        return samples

    @staticmethod
    def draw_patch(data):
        centers = data["anchors"]
        center = centers[np.random.randint(len(centers))] + np.random.randint(-5, 6, 3)
        upper = np.asarray(data["base"].shape)
        start = np.clip(center - np.array(PATCH) // 2, 0, np.maximum(upper - PATCH, 0))
        window = tuple(slice(left, left + size) for left, size in zip(start, PATCH))
        extra = [(0, max(0, size - extent)) for size, extent in zip(PATCH, upper)]
        into = np.pad(data["inputs"][(slice(None), *window)], [(0, 0), *extra])
        goals = np.stack([np.pad(data[name][window], extra) for name in ("base", "target", "near")])
        for axis in (0, 1):
            if np.random.random() < 0.5:
                into = np.flip(into, axis + 1)
                goals = np.flip(goals, axis + 1)
        return np.ascontiguousarray(into), np.ascontiguousarray(goals)


class CaseBatches:
    """Shuffle groups of six patches so each case read supplies several patches."""
    def __init__(self, data, batch):
        self.data = data
        self.batch = batch
        self.groups = [list(range(case * data.per_case + start, case * data.per_case + min(start + 6, data.per_case)))
                       for case in range(len(data.paths)) for start in range(0, data.per_case, 6)]

    def __len__(self):
        return (len(self.data) + self.batch - 1) // self.batch

    def __iter__(self):
        indices = [index for group in torch.randperm(len(self.groups)).tolist() for index in self.groups[group]]
        for start in range(0, len(indices), self.batch):
            yield indices[start:start + self.batch]


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        width = 16
        self.stem = nn.Conv3d(4, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv3d(width, width, 3, dilation=d, padding=d) for d in (1, 2, 3))
        self.head = nn.Conv3d(width, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs):
        hidden = F.silu(self.stem(inputs))
        for block in self.blocks:
            hidden = hidden + 0.5 * F.silu(block(hidden))
        return self.head(hidden).float().tanh() * 360 * inputs[:, 3:4]


def average_window(x):
    for kernel in ((7, 1, 1), (1, 7, 1), (1, 1, 7)):
        x = F.avg_pool3d(x, kernel, stride=1)
    return x


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def loss_function(correction, goals):
    base, target, near = goals.split(1, dim=1)
    result = (base + correction).clamp(-1000, 3000) / 4000
    target = target.clamp(-1000, 3000) / 4000
    absolute = weighted_mean((result - target).abs(), near) * (4000 / 250)
    local = average_window(torch.cat((result, target, result.square(), target.square(), result * target), dim=1))
    mr, mt, rr, tt, rt = local.split(1, dim=1)
    variance = (rr - mr.square() + tt - mt.square()).clamp_min(0) * (343 / 342)
    covariance = (rt - mr * mt) * (343 / 342)
    ssim = ((2 * mr * mt + 0.01**2) * (2 * covariance + 0.03**2)) / (
        (mr.square() + mt.square() + 0.01**2) * (variance + 0.03**2))
    structure = weighted_mean(1 - ssim, near[:, :, 3:-3, 3:-3, 3:-3])
    grad_error = (result - target).diff(dim=-1).abs()
    axial = weighted_mean(grad_error, near[:, :, :, :, 1:] * near[:, :, :, :, :-1]) * (4000 / 250)
    return absolute + 0.9 * structure + 0.15 * axial


@torch.inference_mode()
def correct(model, inputs, *, device=DEVICE):
    image = torch.from_numpy(inputs[None]).to(device, memory_format=torch.channels_last_3d)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(image)[0, 0].cpu().numpy()


def monitor_case(projection, correction):
    truth, base, valid, old, points, weights = projection
    target = np.clip(truth, -1000, 3000)
    if correction is None:
        return [float(np.abs(np.clip(base, -1000, 3000) - target).mean(dtype=np.float64))] * len(SCALES)
    displacement = ndimage.map_coordinates(correction, points, order=1, mode="constant", cval=0,
                                             prefilter=False).reshape(old.shape)
    scores = []
    for gain in SCALES:
        refined = np.clip(np.rint(old + np.float32(gain) * displacement), -32768, 32767) - old
        prediction = base.copy()
        prediction[valid] += np.sum(refined * weights, axis=0).astype(np.float32)
        scores.append(float(np.abs(np.clip(prediction, -1000, 3000) - target).mean(dtype=np.float64)))
    return scores
