# -*- coding: utf-8 -*-
"""Backbone construction.

``build_official()`` instantiates the published ``yolo26n.yaml`` through the
Ultralytics package and, when wavelet downsampling is requested, replaces every
stride-2 3x3 convolution by :class:`WaveletPool` at the declared channel widths.

``NanoBackbone`` is the same graph in plain PyTorch: width 0.25, depth 0.50,
outputs at strides 8/16/32 with 64/128/256 channels.
"""
import torch
import torch.nn as nn

from .common import ConvBNSiLU, CSPStage, WaveletPool


class SPPF(nn.Module):
    """Spatial pyramid pooling - fast, the last stage of the nano backbone."""

    def __init__(self, c, k=5):
        super().__init__()
        c_half = max(c // 2, 1)
        self.cv1 = ConvBNSiLU(c, c_half, 1)
        self.cv2 = ConvBNSiLU(4 * c_half, c, 1)
        self.pool = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        y = self.cv1(x)
        y1 = self.pool(y)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.cv2(torch.cat([y, y1, y2, y3], dim=1))


class NanoBackbone(nn.Module):
    """Nano graph with optional wavelet downsampling.

    Base widths (64, 128, 256, 512, 1024) are scaled by ``width`` and the block
    repeat count by ``depth``, following the two multipliers of the YAML.  The
    stride-2 operator of every stage is the only thing that changes when
    ``wavelet`` is enabled, which keeps the comparison against the CBS
    baseline a single-operator substitution.
    """

    def __init__(self, width=0.25, depth=0.50, wavelet=True, nc=0):
        super().__init__()
        w = lambda c: max(int(round(c * width)), 8)
        d = lambda n: max(int(round(n * depth)), 1)
        c1, c2, c3, c4 = w(64), w(128), w(256), w(512)

        down = lambda ci, co: WaveletPool(ci, co) if wavelet else ConvBNSiLU(ci, co, 3, 2)

        self.stem = ConvBNSiLU(3, c1, 3, 2)          # /2
        self.stage1 = nn.Sequential(down(c1, c2), CSPStage(c2, c2, d(3)))    # /4
        self.stage2 = nn.Sequential(down(c2, c3), CSPStage(c3, c3, d(6)))    # /8  -> P3
        self.stage3 = nn.Sequential(down(c3, c4), CSPStage(c4, c4, d(6)))    # /16 -> P4
        self.stage4 = nn.Sequential(down(c4, c4), CSPStage(c4, c4, d(3)), SPPF(c4))  # /32 -> P5
        self.out_channels = (c3, c4, c4)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p3, p4, p5


class WaveletPoolAdapter(nn.Module):
    """Drop-in replacement for a stride-2 CBS layer inside a foreign graph.

    The wrapped layer keeps its input and output widths, so the surrounding
    graph is untouched; only the reduction operator changes.
    """

    def __init__(self, base):
        super().__init__()
        conv = base.conv
        assert conv.stride == (2, 2), "adapter expects a stride-2 layer"
        self.pool = WaveletPool(conv.in_channels, conv.out_channels)

    def forward(self, x):
        return self.pool(x)


def install_wavelet(module, _depth=0):
    """Replace every stride-2 3x3 convolution of a foreign graph in place.

    Ultralytics layers expose their convolution as ``.conv``; a layer that
    already is a :class:`WaveletPoolAdapter` is skipped so the function is
    idempotent.
    """
    for name, child in module.named_children():
        inner = getattr(child, "conv", None)
        if (isinstance(inner, nn.Conv2d) and inner.stride == (2, 2)
                and inner.kernel_size == (3, 3)
                and not isinstance(child, WaveletPoolAdapter)):
            setattr(module, name, WaveletPoolAdapter(child))
        else:
            install_wavelet(child, _depth + 1)
    return module


def build_official(yaml_path, wavelet=True, imgsz=640):
    """Instantiate the published nano configuration through Ultralytics.

    Raises ImportError when the package is absent; callers fall back to
    :class:`NanoBackbone`.
    """
    from ultralytics.nn.tasks import DetectionModel  # noqa: WPS433  (optional dep)

    det = DetectionModel(yaml_path, ch=3, nc=1, verbose=False)
    layers = list(det.model)
    # keep the layers that lead to the stride-32 output; the detection head is
    # dropped because both heads of this work are built separately
    trunk = nn.Sequential(*[m for m in layers if not hasattr(m, "stride") or int(getattr(m, "stride", 1)) < 32])
    if wavelet:
        trunk = install_wavelet(trunk)
    strides, feats = [], {}

    def hook(idx):
        def fn(_m, _i, out):
            t = out[0] if isinstance(out, (list, tuple)) else out
            if t.dim() == 4 and t.shape[-1] >= imgsz // 64:
                feats.setdefault(idx, t)
        return fn

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(trunk)]
    with torch.no_grad():
        trunk(torch.zeros(1, 3, imgsz, imgsz))
    for h in handles:
        h.remove()
    ordered = [feats[k] for k in sorted(feats)]
    picks = {}
    for t in ordered:
        s = imgsz // t.shape[-1]
        picks.setdefault(s, t)
    if not all(s in picks for s in (8, 16, 32)):
        raise RuntimeError("could not locate the stride 8/16/32 outputs of %s" % yaml_path)
    return _OfficialWrapper(trunk, (picks[8], picks[16], picks[32]))


class _OfficialWrapper(nn.Module):
    def __init__(self, trunk, probe):
        super().__init__()
        self.trunk = trunk
        self.out_channels = tuple(t.shape[1] for t in probe)

    def forward(self, x):
        feats = {}
        handles = []

        def hook(idx):
            def fn(_m, _i, out):
                t = out[0] if isinstance(out, (list, tuple)) else out
                if t.dim() == 4:
                    feats[idx] = t
            return fn

        for i, m in enumerate(self.trunk):
            handles.append(m.register_forward_hook(hook(i)))
        y = self.trunk(x)
        for h in handles:
            h.remove()
        ordered = [feats[k] for k in sorted(feats)]
        by_stride = {}
        h_img = x.shape[-1]
        for t in ordered:
            by_stride.setdefault(h_img // t.shape[-1], t)
        return by_stride[8], by_stride[16], by_stride[32]


def build_backbone(cfg, prefer_official=True):
    """Return a backbone module for the configuration dictionary ``cfg``."""
    if prefer_official and cfg.get("official_yaml"):
        try:
            return build_official(cfg["official_yaml"], wavelet=cfg.get("wavelet", True),
                                  imgsz=cfg.get("imgsz", 640))
        except ImportError:
            pass
    return NanoBackbone(width=cfg.get("width", 0.25), depth=cfg.get("depth", 0.50),
                        wavelet=cfg.get("wavelet", True))
