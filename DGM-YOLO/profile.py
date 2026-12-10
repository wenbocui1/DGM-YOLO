# -*- coding: utf-8 -*-
"""Parameter, FLOPs and latency report.

    python profile.py --what full     --config configs/full.yaml
    python profile.py --what baseline --config configs/baseline.yaml

One complete forward pass at 640x640 per model, head and refinement included.
"""
import argparse
import json
import os

import torch

from lwdpcb.config import load_config
from lwdpcb.models.detector import LWDPCB
from lwdpcb.models.baseline import build_baseline
from lwdpcb.utils.profiling import report, measure_latency


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--what", default="full", choices=["full", "baseline"])
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cuda")
    p.add_argument("--latency", action="store_true")
    p.add_argument("--out", default="runs")
    return p.parse_args()


def main():
    a = parse()
    cfg = load_config(path=a.config, imgsz=a.imgsz)
    if a.what == "baseline":
        model = build_baseline(cfg)
    else:
        model = LWDPCB(cfg)

    res = {"what": a.what, "config": os.path.basename(a.config), "imgsz": a.imgsz}
    res.update(report(model, imgsz=a.imgsz, device=a.device))
    if a.latency:
        res.update(measure_latency(model, imgsz=a.imgsz, device=a.device))
    print(json.dumps(res, indent=2))

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"profile_{a.what}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
