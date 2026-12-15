'''V3 acquisition-robust prediction blend.'''
import logging

import numpy as np
import torch
from torch import nn

from .cta_data import HU_MAX, HU_MIN, HU_SCALE, write_json
from .cta_models import SliceGenerator
from .runtime import sha256
from .train_cta import DEVICE, PairedSlices, amp, load_checkpoint, loader, save_checkpoint

LOGGER = logging.getLogger(__name__)
PRECISION = "bf16"
FORMAT = torch.contiguous_format
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


class GeneratorBlend(nn.Module):
    def __init__(self, anchor, adapted, weight):
        super().__init__()
        self.anchor = anchor if weight < 1 else None
        self.adapted = adapted if weight > 0 else None
        self.weight = weight

    def forward(self, inputs):
        if self.anchor is None:
            return self.adapted(inputs)
        if self.adapted is None:
            return self.anchor(inputs)
        return self.anchor(inputs).lerp(self.adapted(inputs), self.weight)


def generator_model(weights, *, device=DEVICE):
    model = SliceGenerator().to(device).eval()
    model.load_state_dict(weights)
    return model


@torch.inference_mode()
def choose_generator(run, data_run, anchor_checkpoint, tune, batch, workers):
    path = run / "generator_blend.pt"
    fitted_checkpoint = run / "generator_best.pt"
    signature = {"anchor_sha256": sha256(anchor_checkpoint),
                 "adapted_sha256": sha256(fitted_checkpoint)}
    if path.exists():
        state = load_checkpoint(path)
        if state["signature"] != signature:
            raise ValueError("The generator candidates changed after choosing the blend")
        return

    anchor = load_checkpoint(anchor_checkpoint)["model"]
    adapted = load_checkpoint(fitted_checkpoint)["model"]
    original, candidate = generator_model(anchor), generator_model(adapted)
    errors = {}
    for acquisition in ("native", "coarse"):
        sums = np.zeros((len(BLEND_WEIGHTS), 2))
        voxels = soft_voxels = 0
        batches = loader(PairedSlices(data_run, tune, 24, False, acquisition), batch, workers, False)
        for plain, reference in batches:
            plain = plain.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            reference = reference.to(DEVICE, non_blocking=True).float().div_(HU_SCALE)
            center = plain[:, 2:3]
            soft = (center > -0.4) & (center < 0.6)
            with amp(PRECISION):
                first, second = original(plain), candidate(plain)
            for i, weight in enumerate(BLEND_WEIGHTS):
                predicted = first.lerp(second, weight).clamp_(HU_MIN / HU_SCALE, HU_MAX / HU_SCALE)
                error = (predicted - reference).abs()
                sums[i] += torch.stack((error.sum(), (error * soft).sum())).cpu().numpy()
            voxels += reference.numel()
            soft_voxels += soft.sum().item()
        errors[acquisition] = (sums * HU_SCALE / np.asarray((voxels, max(1, soft_voxels)))).tolist()
    scores = 0.55 * np.asarray(errors["native"]) + 0.45 * np.asarray(errors["coarse"])
    weighted = scores @ np.asarray((0.7, 0.3))
    selected = int(np.argmin(weighted))
    weight = BLEND_WEIGHTS[selected]
    save_checkpoint(path, {"v3_fraction": weight, "anchor": anchor, "adapted": adapted, "signature": signature})
    write_json(run / "generator_selection.json", {"weights": list(BLEND_WEIGHTS), "tune_scores": weighted.tolist(),
                                                  "paired_mae": errors, "v3_fraction": weight})
    LOGGER.info("Selected V3 generator fraction %.2f, clean/coarse tuning score %.2f HU", weight, weighted[selected])
