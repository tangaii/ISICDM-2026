"""GPAL DeltaFusion model with optional global supervision and bounded residual."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from .settings import DHW, GRID
from .delta_fusion import DeltaFusionClassifier

class Evidence(NamedTuple):
    base: torch.Tensor
    hu: torch.Tensor
    local: torch.Tensor | None
    scta_roi: torch.Tensor | None

def project(width=128):
    return nn.Sequential(nn.Linear(864, width), nn.LayerNorm(width), nn.GELU())

def apply_layers(layers, x, dropout=True):
    if dropout:
        return layers(x)
    for layer in layers:
        if not isinstance(layer, nn.Dropout):
            x = layer(x)
    return x

def weighted_pool(weights, patch_n, patch_s):
    with torch.autocast(patch_n.device.type, enabled=False):
        w = weights.flatten(start_dim=1).float()
        w = (w / (w.sum(dim=1, keepdim=True) + 1e-6)).unsqueeze(1)
        n = torch.bmm(w, patch_n.float()).squeeze(1)
        s = torch.bmm(w, patch_s.float()).squeeze(1)
        return n, s

class RDeltaFusion(DeltaFusionClassifier):
    """E14 G2-compatible state layout with GPAL logit controls."""
    def __init__(self, features=(), pretrained=False):
        super().__init__(pretrained=pretrained)
        self.has_roi = 'aorta' in features
        self.has_absolute = False
        if self.has_roi:
            with torch.random.fork_rng(devices=[]):
                self.ncct_roi = project()
                self.scta_roi = project()
                self.local_head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 128),
                                                nn.GELU(), nn.Dropout(.15), nn.Linear(128, 1))
                nn.init.zeros_(self.local_head[-1].weight)
                nn.init.zeros_(self.local_head[-1].bias)

    def encode_pair(self, ncct, scta, delta_hu):
        if ncct.shape != scta.shape or ncct.shape != delta_hu.shape or ncct.shape[1:] != (1, *DHW):
            raise ValueError('unaligned NCCT, sCTA or HU Delta')
        left = self.backbone(ncct, is_training=True)
        right = self.backbone(scta, is_training=True)
        for output in (left, right):
            if (output['x_norm_clstoken'].shape != (len(ncct), 864)
                    or output['x_norm_patchtokens'].shape != (len(ncct), 1400, 864)):
                raise ValueError('official FlexiCT CLS or patch shape differs')
        base = torch.cat((left['x_norm_clstoken'], right['x_norm_clstoken']), dim=1)
        hu = self.delta_pool(delta_hu).flatten(1)
        return base, hu, left['x_norm_patchtokens'], right['x_norm_patchtokens']

    def pool_evidence(self, encoded, weights):
        base, hu, patch_n, patch_s = encoded
        if not self.has_roi or weights is None:
            return Evidence(base, hu, None, None)
        if weights.shape != (len(base), *GRID):
            raise ValueError('aortic weights are outside the classifier grid')
        n, s = weighted_pool(weights, patch_n, patch_s)
        local_n, local_s = self.ncct_roi(n), self.scta_roi(s)
        local = torch.cat((local_n, local_s, torch.zeros_like(local_n)), dim=1)
        return Evidence(base, hu, local, s)

    def evidence(self, ncct, scta, delta_hu, weights=None):
        return self.pool_evidence(self.encode_pair(ncct, scta, delta_hu), weights)

    def logits(self, evidence, *, dropout=True, bounded=False, tau=2.0, local_seed=None, global_only=False):
        enhancement = apply_layers(self.delta_projection, evidence.hu, dropout) * self.delta_gate(evidence.base)
        global_features = torch.cat((evidence.base, enhancement), dim=1)
        base = apply_layers(self.head, global_features, dropout).squeeze(1).float()
        if evidence.local is None or global_only:
            zero = torch.zeros_like(base)
            return base, base, zero, zero
        if local_seed is not None and dropout:
            with torch.random.fork_rng(devices=[evidence.local.device.index]):
                torch.cuda.manual_seed(local_seed)
                raw = self.local_head(evidence.local).squeeze(1).float()
        else:
            raw = apply_layers(self.local_head, evidence.local, dropout).squeeze(1).float()
        effective = (tau * torch.tanh(raw.float() / tau)) if bounded else raw
        return base + effective, base, raw, effective

    def forward(self, ncct, scta, delta_hu, weights=None, bounded=False):
        return self.logits(self.evidence(ncct, scta, delta_hu, weights), bounded=bounded)[0]

