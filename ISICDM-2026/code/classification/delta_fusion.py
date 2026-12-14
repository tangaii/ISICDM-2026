'''Shared FlexiCT-3D encoder and enhancement difference fusion.'''
from pathlib import Path
from torch import nn
import torch
from safetensors.torch import load_file

from .flexi_ct.backbone_config import _BACKBONE_KWARGS
from .flexi_ct.models import flexi_ct_backbone_base

FLEXICT = Path(__file__).resolve().parents[2] / "weights/pretrained/FlexiCT-3D.safetensors"


def build_encoder(pretrained, weights=FLEXICT):
    encoder = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
    if pretrained:
        tensors = load_file(str(weights), device="cpu")
        state = {key.removeprefix("backbone."): tensor for key, tensor in tensors.items()
                 if key.startswith("backbone.")}
        encoder.load_state_dict(state, strict=True)
    encoder.patch_embed_3D.set_patch_size(16)
    encoder.patch_size = 16
    return encoder


class DeltaFusionClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = build_encoder(pretrained)
        self.delta_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
        self.delta_projection = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.15))
        self.delta_gate = nn.Sequential(nn.Linear(1728, 64), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 256), nn.GELU(),
                                  nn.Dropout(0.35), nn.Linear(256, 1))

    def features(self, ncct, scta, delta):
        ncct_features = self.backbone(ncct, is_training=True)["x_norm_clstoken"]
        scta_features = self.backbone(scta, is_training=True)["x_norm_clstoken"]
        base = torch.cat((ncct_features, scta_features), dim=1)
        enhancement = self.delta_projection(self.delta_pool(delta).flatten(1)) * self.delta_gate(base)
        return torch.cat((base, enhancement), dim=1)

    def forward(self, ncct, scta, delta):
        return self.head(self.features(ncct, scta, delta)).squeeze(1)
