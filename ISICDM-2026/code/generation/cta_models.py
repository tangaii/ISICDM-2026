'''2.5D residual U-Net used by the synthesis stages.'''
import torch
from torch import nn
from torch.nn import functional as F


def slice_context(centers, depth):
    offsets = torch.arange(-2, 3, device=centers.device)
    return (centers[:, None] + offsets).clamp(0, depth - 1)


CONTEXT_SLICES = 5


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.SiLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.SiLU(inplace=True),
        )


class SliceGenerator(nn.Module):
    """Predict an HU correction for the middle slice of five adjacent slices."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([
            ConvBlock(CONTEXT_SLICES, 16),
            ConvBlock(16, 32, stride=2),
            ConvBlock(32, 48, stride=2),
            ConvBlock(48, 80, stride=2),
        ])
        self.decoder = nn.ModuleList([
            ConvBlock(80 + 48, 48),
            ConvBlock(48 + 32, 32),
            ConvBlock(32 + 16, 16),
        ])
        self.correction = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x):
        features = []
        code = x
        for layer in self.encoder:
            code = layer(code)
            features.append(code)
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            upsampled = F.interpolate(code, size=skip.shape[-2:], mode="nearest")
            code = layer(torch.cat((upsampled, skip), dim=1))
        return x[:, 2:3] + 1.2 * self.correction(code).float().tanh()
