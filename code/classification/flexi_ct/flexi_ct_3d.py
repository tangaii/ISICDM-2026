"""Flexi_CT_3D: 3D CT ViT backbone (DINOv3 SSL on CT volumes)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .backbone_config import _BACKBONE_KWARGS, _load_teacher_into_backbone
from .models import flexi_ct_backbone_base


class Flexi_CT_3D(nn.Module):
    def __init__(self, checkpoint_path: str, device: str | torch.device = "cuda"):
        super().__init__()
        self.backbone = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
        _load_teacher_into_backbone(self.backbone, checkpoint_path)
        self.to(device)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: [B, 1, D, H, W] with D, H, W divisible by patch_size (8)."""
        out = self.backbone(x, is_training=True)
        return {
            "cls_token": out["x_norm_clstoken"],          # [B, D]
            "patch_tokens": out["x_norm_patchtokens"],    # [B, N, D]
        }
