# -*- coding: utf-8 -*-
"""Structural checks.

Needs numpy only: split indices, strict k-shot support set, invariance of the
band-retention ratio under global gain and channel duplication. Needs torch:
SADF weight orientation, one-to-one matching, exact Haar reconstruction, one
forward pass on the small backbone.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lwdpcb.config import load_splits
from lwdpcb.data.support import build_support_set, support_statistics
from analysis.spectral_retention import retention


def test_split3():
    splits = load_splits()
    assert splits["pku"]["splits"]["3"]["novel"] == [0, 3], "PKU split 3 must be 0 and 3"
    assert splits["deeppcb"]["splits"]["3"]["novel"] == [0, 3]
    print("[ok] split 3 of both datasets is {0, 3}")


def _fake_items(n_img=40, per_img=6):
    items = []
    for i in range(n_img):
        boxes = np.array([[10 + 5 * j, 10, 20 + 5 * j, 20] for j in range(per_img)], np.float32)
        labels = np.array([j % 6 for j in range(per_img)], np.int64)
        items.append({"image": f"img_{i}.jpg", "boxes_xyxy": boxes,
                      "labels": labels, "size": (640.0, 640.0)})
    return items


def test_support_strict():
    items = _fake_items()
    for k in (1, 5, 10, 30):
        sup = build_support_set(items, [0, 3], k, seed=0)
        stats = support_statistics(sup, [0, 3])
        assert all(v == k for v in stats.values()), f"k={k} gives {stats}"
        for s in sup:
            assert set(np.unique(s["labels"]).tolist()) <= {0, 3}, "leaked class"
    print("[ok] support set is strictly k-shot and keeps only the selected boxes")


def test_sadf_orientation():
    try:
        import torch
        from lwdpcb.losses.sadf import shape_weights
    except Exception as exc:
        print(f"[skip] SADF orientation: {exc}")
        return

    gt_wide = torch.tensor([[0.5, 0.5, 0.4, 0.1]])     # w > h
    gt_tall = torch.tensor([[0.5, 0.5, 0.1, 0.4]])     # h > w
    hw, ww = shape_weights(gt_wide)
    assert hw.item() < ww.item(), "wide box must weight the x offset less"
    hw2, ww2 = shape_weights(gt_tall)
    assert hw2.item() > ww2.item(), "tall box must weight the y offset less"
    sq = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    hw3, ww3 = shape_weights(sq)
    assert abs(hw3.item() - 1.0) < 1e-6 and abs(ww3.item() - 1.0) < 1e-6
    print(f"[ok] SADF weights: wide ({hw.item():.2f},{ww.item():.2f}), "
          f"tall ({hw2.item():.2f},{ww2.item():.2f}), square (1,1)")


def test_hungarian():
    try:
        import torch
        from lwdpcb.models.assigner import match_one_to_one
    except Exception as exc:
        print(f"[skip] one-to-one matching: {exc}")
        return

    boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2],
                          [0.8, 0.8, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1]])
    scores = torch.zeros(4, 3)
    scores[0, 0] = 5.0
    scores[1, 1] = 5.0
    scores[2, 0] = 4.0
    gt = torch.tensor([[0.21, 0.21, 0.1, 0.1], [0.51, 0.51, 0.2, 0.2]])
    lab = torch.tensor([0, 1])
    pi, gi = match_one_to_one(boxes, scores, lab, gt)
    assert len(set(pi.tolist())) == len(pi.tolist()), "a prediction was used twice"
    assert len(set(gi.tolist())) == len(gi.tolist()), "a box was matched twice"
    print(f"[ok] one-to-one matching returns pred {pi.tolist()} for gt {gi.tolist()}")


def test_retention_invariance():
    rng = np.random.RandomState(0)
    f = rng.randn(8, 32, 32)
    r0 = retention(f)
    r1 = retention(f * 7.5)
    r2 = retention(np.concatenate([f, f], axis=0))
    assert abs(r0 - r1) < 1e-9, (r0, r1)
    assert abs(r0 - r2) < 1e-9, (r0, r2)
    print(f"[ok] retention invariant to gain and channel duplication ({r0:.4f})")


def test_wavelet_reconstruction():
    """Eq. (6): the orthonormal Haar analysis is inverted exactly."""
    try:
        import torch
        from lwdpcb.models.common import WaveletPool
    except Exception as exc:
        print(f"[skip] wavelet reconstruction: {exc}")
        return
    wp = WaveletPool(4, 8)
    x = torch.randn(2, 4, 16, 16)
    ll, lh, hl, hh = wp.analysis(x)
    rec = wp.reconstruct(ll, lh, hl, hh)
    err = (rec - x).abs().max().item()
    assert err < 1e-5, f"reconstruction error {err}"
    print(f"[ok] Haar analysis inverted to {err:.2e}")


def test_network_if_torch():
    try:
        import torch
        from lwdpcb.config import load_config
        from lwdpcb.models.detector import LWDPCB
    except Exception as exc:
        print(f"[skip] network check: {exc}")
        return
    cfg = load_config("full")
    cfg["backbone"] = {"type": "nano", "depth": 0.50, "width": 0.25, "wavelet": True}
    cfg["imgsz"] = 128
    model = LWDPCB(cfg)
    x = torch.zeros(1, 3, 128, 128)
    out = model(x)
    assert out["boxes"].shape[1] == cfg["num_boxes"]
    assert out["scores"].shape[-1] == cfg["num_classes"]
    print(f"[ok] forward pass: {tuple(out['boxes'].shape)} boxes, "
          f"{tuple(out['scores'].shape)} scores")


if __name__ == "__main__":
    test_split3()
    test_support_strict()
    test_sadf_orientation()
    test_hungarian()
    test_retention_invariance()
    test_wavelet_reconstruction()
    test_network_if_torch()
    print("\nall checks passed")
