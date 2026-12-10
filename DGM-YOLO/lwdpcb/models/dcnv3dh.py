# -*- coding: utf-8 -*-
"""DCNv3-DH: scale / spatial / channel dynamic head, Eq. (11).

Level weighting, deformable aggregation, channel gating, in that order. The
classification map built here is the one rescoring samples.
"""
import torch
import torch.nn as nn

try:  # torchvision carries the deformable op used for the spatial branch
    from torchvision.ops import deform_conv2d

    _HAS_DCN = True
except Exception:  # pragma: no cover - fallback keeps the module importable
    _HAS_DCN = False


class ScaleAttention(nn.Module):
    """One gate per pyramid level, from the pooled feature of that level.

    The gates are normalised across levels and rescaled to mean one, so the
    branch redistributes weight between levels without changing the overall
    activation scale.
    """

    def __init__(self, c):
        super().__init__()
        self.fc = nn.Linear(c, 1)

    def forward(self, feats):
        s = torch.cat([self.fc(f.mean(dim=(2, 3))) for f in feats], dim=1)   # (B,L)
        w = torch.softmax(s, dim=1) * len(feats)
        return [f * w[:, i].view(-1, 1, 1, 1) for i, f in enumerate(feats)]


class SpatialDCN(nn.Module):
    """Modulated deformable convolution; plain convolution if torchvision is absent."""

    def __init__(self, c, k=3):
        super().__init__()
        self.k = k
        self.offset = nn.Conv2d(c, 3 * k * k, 3, padding=k // 2)
        self.weight = nn.Parameter(torch.empty(c, c, k, k))
        nn.init.kaiming_normal_(self.weight)

    def forward(self, f):
        off = self.offset(f)
        o1, o2, m = off.split(self.k * self.k, dim=1)
        if _HAS_DCN:
            return deform_conv2d(f, torch.cat([o1, o2], dim=1), self.weight,
                                 bias=None, stride=1, padding=self.k // 2,
                                 mask=torch.sigmoid(m))
        return nn.functional.conv2d(f, self.weight, padding=self.k // 2)


class ChannelAttention(nn.Module):
    """Dynamic ReLU style gate conditioned on the pooled feature of the level."""

    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c, c)
        self.fc2 = nn.Linear(c, c)

    def forward(self, f):
        g = f.mean(dim=(2, 3))
        a1 = torch.sigmoid(self.fc1(g)).view(-1, f.shape[1], 1, 1)
        a2 = torch.sigmoid(self.fc2(g)).view(-1, f.shape[1], 1, 1)
        return torch.maximum(a1 * f, a2 * f)


class DCNv3DH(nn.Module):
    def __init__(self, c, num_classes):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(c), nn.SiLU(inplace=True))
        self.scale = ScaleAttention(c)
        self.spatial = SpatialDCN(c)
        self.channel = ChannelAttention(c)
        self.cls = nn.Conv2d(c, num_classes, 1)

    def forward(self, feats):
        """feats: list of three (B,C,H,W) tensors -> (refined feats, cls maps)."""
        x = [self.stem(f) for f in feats]
        x = self.scale(x)
        x = [self.channel(self.spatial(t)) for t in x]
        return x, [self.cls(t) for t in x]
