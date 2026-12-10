# -*- coding: utf-8 -*-
"""Blocks shared by backbone, neck and heads.

Waveletpool implements Eqs. (4)--(6): separable Haar analysis with factor-two
subsampling, subband concatenation, a single 1x1 fusion and the matching
synthesis. The filters are orthonormal buffers, so they carry no parameters and
the synthesis is exact.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNSiLU(nn.Module):
    """Conv - BatchNorm - SiLU, the CBS block of the YOLO family."""

    def __init__(self, c_in, c_out, k=1, s=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = ConvBNSiLU(c, c, 1)
        self.cv2 = ConvBNSiLU(c, c, 3)

    def forward(self, x):
        return x + self.cv2(self.cv1(x))


class CSPStage(nn.Module):
    """CSP block: split the channels, run n bottlenecks on one branch, concat."""

    def __init__(self, c_in, c_out, n=1):
        super().__init__()
        c_half = max(c_out // 2, 1)
        self.cv1 = ConvBNSiLU(c_in, c_half, 1)
        self.cv2 = ConvBNSiLU(c_in, c_half, 1)
        self.blocks = nn.Sequential(*[Bottleneck(c_half) for _ in range(n)])
        self.cv3 = ConvBNSiLU(2 * c_half, c_out, 1)

    def forward(self, x):
        return self.cv3(torch.cat([self.cv1(x), self.blocks(self.cv2(x))], dim=1))


def _haar_filters():
    lo = torch.tensor([1.0, 1.0]) / (2.0 ** 0.5)
    hi = torch.tensor([1.0, -1.0]) / (2.0 ** 0.5)
    return lo.view(1, 1, 1, 2), hi.view(1, 1, 1, 2)


class WaveletPool(nn.Module):
    r"""Frequency-preserving downsampling with orthonormal Haar filters.

    For an input tensor of size ``C x H x W`` the analysis is separable along
    rows and columns with stride two, which gives four subbands of size
    ``C x H/2 x W/2``.  They are concatenated on the channel axis and fused to
    the target width by one 1x1 convolution, so the LL approximation and the
    three detail streams all survive the reduction.
    """

    def __init__(self, c_in, c_out):
        super().__init__()
        lo, hi = _haar_filters()
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        self.fuse = nn.Conv2d(4 * c_in, c_out, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    @staticmethod
    def _along_width(x, k):
        b, c, h, w = x.shape
        y = F.conv2d(x.reshape(b * c, 1, h, w), k, stride=(1, 2))
        return y.reshape(b, c, y.shape[2], y.shape[3])

    @staticmethod
    def _along_height(x, k):
        b, c, h, w = x.shape
        y = F.conv2d(x.reshape(b * c, 1, h, w).transpose(2, 3), k, stride=(1, 2))
        y = y.transpose(2, 3)
        return y.reshape(b, c, y.shape[2], y.shape[3])

    def analysis(self, x):
        """Return (LL, LH, HL, HH); LH is horizontal detail, HL vertical."""
        rows_lo = self._along_width(x, self.lo)
        rows_hi = self._along_width(x, self.hi)
        ll = self._along_height(rows_lo, self.lo)
        lh = self._along_height(rows_lo, self.hi)
        hl = self._along_height(rows_hi, self.lo)
        hh = self._along_height(rows_hi, self.hi)
        return ll, lh, hl, hh

    def forward(self, x):
        ll, lh, hl, hh = self.analysis(x)
        out = torch.cat([ll, lh, hl, hh], dim=1)
        return self.act(self.bn(self.fuse(out)))

    # ------------------------------------------------------------------
    @staticmethod
    def _syn_width(x, k):
        b, c, h, w = x.shape
        y = F.conv_transpose2d(x.reshape(b * c, 1, h, w), k, stride=(1, 2))
        return y.reshape(b, c, y.shape[2], y.shape[3])

    @staticmethod
    def _syn_height(x, k):
        b, c, h, w = x.shape
        y = F.conv_transpose2d(x.reshape(b * c, 1, h, w).transpose(2, 3), k, stride=(1, 2))
        y = y.transpose(2, 3)
        return y.reshape(b, c, y.shape[2], y.shape[3])

    def reconstruct(self, ll, lh, hl, hh):
        """Inverse of ``analysis``; exact for even spatial sizes.

        The synthesis filters are the analysis filters used as a transposed
        convolution, which is the adjoint of the stride-two analysis and,
        because the filters are orthonormal, also its inverse.  The order of
        the two separable steps is reversed with respect to the analysis.
        """
        rows_lo = self._syn_height(ll, self.lo) + self._syn_height(lh, self.hi)
        rows_hi = self._syn_height(hl, self.lo) + self._syn_height(hh, self.hi)
        return self._syn_width(rows_lo, self.lo) + self._syn_width(rows_hi, self.hi)
