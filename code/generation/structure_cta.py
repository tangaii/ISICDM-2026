'''V4 structure-aware prediction blend and frozen weight loader.'''
import logging

import numpy as np
import torch
from torch.nn import functional as F

from .cta_data import HU_MAX, HU_MIN, HU_SCALE, write_json
from .robust_cta import PRECISION, GeneratorBlend, generator_model
from .runtime import sha256
from .train_cta import (DEVICE, PairedSlices, amp, generator_tune_score,
                        load_checkpoint, loader, local_ssim, save_checkpoint)

LOGGER = logging.getLogger(__name__)
GENERATOR_MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)


def v3_generator(state, *, device=DEVICE):
    fraction = state["v3_fraction"]
    anchor = generator_model(state["anchor"], device=device) if fraction < 1 else None
    adapted = generator_model(state["adapted"], device=device) if fraction > 0 else None
    return GeneratorBlend(anchor, adapted, fraction).eval()


def load_generator_weight(path, *, device=DEVICE):
    state = load_checkpoint(path)
    fraction = state["fraction"]
    anchor = v3_generator(state["previous"], device=device) if fraction < 1 else None
    adapted = generator_model(state["adapted"], device=device) if fraction > 0 else None
    return GeneratorBlend(anchor, adapted, fraction).eval().requires_grad_(False)


@torch.inference_mode()
def choose_generator(args, data_run, tune):
    destination = args.run / "generator_blend.pt"
    previous_path = args.prior / "generator_blend.pt"
    adapted_path = args.run / "generator_best.pt"
    signature = {"previous_sha256": sha256(previous_path), "adapted_sha256": sha256(adapted_path)}
    if destination.is_file():
        if load_checkpoint(destination).get("signature") != signature:
            raise ValueError("V4 blend candidates changed in this run")
        return
    previous = load_checkpoint(previous_path)
    adapted = load_checkpoint(adapted_path)["model"]
    anchor, candidate = v3_generator(previous), generator_model(adapted)
    acquired = {}
    for condition in ("native", "coarse"):
        batches = loader(PairedSlices(data_run, tune, 24, False, condition), args.batch, args.workers, False)
        sums = torch.zeros((len(GENERATOR_MIXES), 3), device=DEVICE, dtype=torch.float64)
        pixels = tissue_pixels = 0
        for images, targets in batches:
            image = images.to(DEVICE, non_blocking=True).float() / HU_SCALE
            target = targets.to(DEVICE, non_blocking=True).float() / HU_SCALE
            with amp(PRECISION):
                original, updated = anchor(image), candidate(image)
            tissue = (image[:, 2:3] > -0.4) & (image[:, 2:3] < 0.6)
            reference = F.avg_pool2d(target - HU_MIN / HU_SCALE, 2)
            for i, weight in enumerate(GENERATOR_MIXES):
                prediction = original.lerp(updated, weight).clamp(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
                error = (prediction - target).abs()
                signal = F.avg_pool2d(prediction - HU_MIN / HU_SCALE, 2)
                ssim = local_ssim(signal, reference, (HU_MAX - HU_MIN) / HU_SCALE)
                sums[i] += torch.stack((error.sum(), (error * tissue).sum(), ssim * len(image)))
            pixels += target.numel()
            tissue_pixels += int(tissue.sum())
        acquired[condition] = [
            {"mae_hu": float(mae * HU_SCALE / pixels), "soft_tissue_mae_hu": float(soft * HU_SCALE / tissue_pixels),
             "compact_ssim": float(ssim / len(batches.dataset))}
            for mae, soft, ssim in sums.tolist()
        ]
    scores = [0.55 * generator_tune_score(native, True) + 0.45 * generator_tune_score(coarse, True)
              for native, coarse in zip(acquired["native"], acquired["coarse"])]
    selected = int(np.argmin(scores))
    fraction = GENERATOR_MIXES[selected]
    write_json(args.run / "generator_selection.json", {
        "v4_fraction": fraction, "candidates": list(GENERATOR_MIXES), "scores": scores, "metrics": acquired,
    })
    save_checkpoint(destination, {"previous": previous, "adapted": adapted, "fraction": fraction, "signature": signature})
    LOGGER.info("Frozen synthesis fraction %.2f, acquisition-weighted structural score %.4f (V3 %.4f)",
                fraction, scores[selected], scores[0])
