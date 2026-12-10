# -*- coding: utf-8 -*-
"""PAN neck on a common projection width.

Backbone outputs of 64, 128 and 256 channels are projected to 64 before fusion, so
every downstream module sees one width at all three strides.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNSiLU, CSPStage


class Neck(nn.Module):
    def __init__(self, in_channels=(64, 128, 256), out_ch=64):
        super().__init__()
        c3, c4, c5 = in_channels
        self.out_ch = out_ch
        self.lat3 = ConvBNSiLU(c3, out_ch, 1)
        self.lat4 = ConvBNSiLU(c4, out_ch, 1)
        self.lat5 = ConvBNSiLU(c5, out_ch, 1)
        self.td4 = CSPStage(out_ch, out_ch, 1)
        self.td3 = CSPStage(out_ch, out_ch, 1)
        self.bu4 = CSPStage(out_ch, out_ch, 1)
        self.bu5 = CSPStage(out_ch, out_ch, 1)

    def forward(self, p3, p4, p5):
        n5 = self.lat5(p5)
        n4 = self.td4(self.lat4(p4) + F.interpolate(n5, size=p4.shape[-2:], mode="nearest"))
        n3 = self.td3(self.lat3(p3) + F.interpolate(n4, size=p3.shape[-2:], mode="nearest"))
        m4 = self.bu4(n4 + F.avg_pool2d(n3, 2, ceil_mode=True))
        m5 = self.bu5(n5 + F.avg_pool2d(m4, 2, ceil_mode=True))
        return n3, m4, m5
