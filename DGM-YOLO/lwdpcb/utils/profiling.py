# -*- coding: utf-8 -*-
"""Parameter, FLOPs and latency counting.

Conv and Linear layers are counted by hooks, the deformable convolution by its own
density rule. ``count_flops`` runs a complete forward pass, so the head and the
refinement are part of the count.
"""
import torch
import torch.nn as nn


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": total, "params_trainable": train,
            "params_M": total / 1e6}


class _MacCounter:
    def __init__(self):
        self.macs = 0
        self.handles = []

    def _conv(self, module, inp, out):
        c_out, h, w = out.shape[1], out.shape[2], out.shape[3]
        k = module.kernel_size[0] * module.kernel_size[1]
        self.macs += int(module.in_channels * c_out * k * h * w / module.groups)

    def _linear(self, module, inp, out):
        n = out.numel() // out.shape[-1]          # rows actually evaluated
        self.macs += int(module.in_features * module.out_features * n)

    def _deform(self, module, inp, out):
        c = out.shape[1]
        k = module.k * module.k
        self.macs += int(inp[0].shape[1] * c * k * out.shape[2] * out.shape[3])

    def attach(self, model):
        from ..models.dcnv3dh import SpatialDCN

        for m in model.modules():
            if isinstance(m, SpatialDCN):
                self.handles.append(m.register_forward_hook(self._deform))
            elif isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._conv))
            elif isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._linear))
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.no_grad()
def count_macs(model, imgsz=640, device="cpu", repeats=3):
    """Mean MACs of one forward pass over ``repeats`` runs."""
    model = model.to(device).eval()
    x = torch.zeros(1, 3, imgsz, imgsz, device=device)
    counter = _MacCounter().attach(model)
    vals = []
    try:
        for _ in range(repeats):
            counter.macs = 0
            model(x)
            vals.append(counter.macs)
    finally:
        counter.detach()
    macs = sum(vals) / max(len(vals), 1)
    return {"macs": macs, "gflops": 2.0 * macs / 1e9}


@torch.no_grad()
def measure_latency(model, imgsz=640, device="cuda", warmup=20, iters=100, fp16=True):
    """Median wall-clock latency of a full forward pass."""
    import time

    model = model.to(device).eval()
    if fp16 and device == "cuda":
        model = model.half()
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    x = torch.zeros(1, 3, imgsz, imgsz, device=device, dtype=dtype)
    for _ in range(warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    med = ts[len(ts) // 2]
    return {"latency_ms": med, "fps": 1000.0 / med}


def report(model, imgsz=640, device="cpu"):
    out = {}
    out.update(count_params(model))
    out.update(count_macs(model, imgsz=imgsz, device=device))
    return out
