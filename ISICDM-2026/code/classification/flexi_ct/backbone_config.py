"""Shared encoder configuration and upstream teacher-checkpoint loader."""

import torch
from torch import nn


_BACKBONE_KWARGS = dict(
    patch_size=8,
    in_chans=1,
    n_storage_tokens=4,
    qkv_bias=False,
    mask_k_bias=True,
    drop_path_rate=0.2,
    layerscale_init=1e-5,
)


def _load_teacher_into_backbone(backbone: nn.Module, ckpt_path: str) -> None:
    """Checkpoint has keys like `backbone.patch_embed_2D.*` plus DINO/iBOT head keys.
    Strip the prefix and drop the head keys before loading."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck["teacher"]
    sd = {
        k[len("backbone."):]: v
        for k, v in sd.items()
        if k.startswith("backbone.") and "ibot" not in k and "dino_head" not in k
    }
    missing, unexpected = backbone.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State-dict mismatch: missing={missing} unexpected={unexpected}")
