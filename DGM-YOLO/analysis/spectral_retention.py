# -*- coding: utf-8 -*-
"""High-frequency band retention.

    R = (1/C) sum_c [ sum_{(u,v) in W_hf} |X_c(u,v)|^2 / sum_{(u,v)} |X_c(u,v)|^2 ]

with the orthonormal DFT and W_hf = {(u,v) : max(|u|/Hs, |v|/Ws) >= 0.25}.
"""
import argparse
import json

import numpy as np


def band_mask(shape, cutoff=0.25):
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.maximum(np.abs(fy), np.abs(fx)) >= cutoff


def retention(feat, cutoff=0.25, eps=1e-12):
    """feat: (C, H, W) real feature map -> retained band fraction."""
    feat = np.asarray(feat, dtype=np.float64)
    if feat.ndim == 2:
        feat = feat[None]
    c, h, w = feat.shape
    spec = np.fft.fft2(feat, norm="ortho")        # orthonormal: Parseval holds
    power = np.abs(spec) ** 2
    mask = band_mask((h, w), cutoff)
    num = power[:, mask].sum(axis=1)
    den = power.reshape(c, -1).sum(axis=1) + eps
    return float(np.mean(num / den))


def compare(pairs, cutoff=0.25):
    """pairs: iterable of (name, feature map)."""
    return {name: retention(f, cutoff) for name, f in pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=float, default=0.25)
    ap.add_argument("--out", default="runs/spectral_retention.json")
    a = ap.parse_args()

    rng = np.random.RandomState(0)
    demo = {
        "white_noise": rng.randn(64, 80, 80),
        "low_pass": np.repeat(np.repeat(
            rng.randn(64, 20, 20), 4, axis=1), 4, axis=2),
    }
    res = compare(demo.items(), a.cutoff)
    for k, v in res.items():
        print(f"{k:<12} retention {v * 100:5.1f}%")

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"cutoff": a.cutoff, "retention": res}, fh, indent=2)
    print(f"\nwritten to {a.out}")
    print("plug the patch-embedding and wavelet-pool feature maps into retention() "
          "to reproduce the four columns of Table 2")


if __name__ == "__main__":
    main()
