# -*- coding: utf-8 -*-
"""Evaluation.

Reports nAP50, nAP75 and mAP over 0.50:0.05:0.95 for the novel classes of a split,
and dumps per-image detections next to the summary.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from lwdpcb.config import load_config, load_splits, build_model
from lwdpcb.data.pcb import PCBDataset, collate, READERS
from lwdpcb.data.support import build_support_set
from lwdpcb.eval.metrics import evaluate, novel_metrics
from lwdpcb.utils.boxops import cxcywh_to_xyxy


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="full")
    p.add_argument("--data", default="pku", choices=["pku", "deeppcb"])
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="3")
    p.add_argument("--shot", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--score-thresh", type=float, default=0.001)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    a = parse()
    cfg = load_config(a.config, imgsz=a.imgsz)
    novel = load_splits()[a.data]["splits"][a.split]["novel"]

    model = build_model(cfg).to(a.device)
    ckpt = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model.eval()

    # the test split never contributes to the support set; the support draw is
    # repeated only to make the record self-describing
    test_items = READERS[a.data](a.root, "test")
    ds = PCBDataset(a.root, dataset=a.data, split="test", imgsz=a.imgsz, items=test_items)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=collate)

    dets, gts, n_img = [], [], 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(a.device)
            out = model.predict(x, score_thresh=a.score_thresh)
            for i, res in enumerate(out):
                b = cxcywh_to_xyxy(res["boxes"].cpu().numpy()) * a.imgsz
                dets.append({"boxes": b, "scores": res["scores"].cpu().numpy(),
                             "labels": res["labels"].cpu().numpy()})
                g = batch["targets"][i]
                gts.append({"boxes": cxcywh_to_xyxy(g["boxes"].numpy()) * a.imgsz,
                            "labels": g["labels"].numpy()})
                n_img += 1

    res = evaluate(dets, gts, num_classes=cfg.get("num_classes", 6))
    nov = novel_metrics(res, novel)
    summary = {"dataset": a.data, "split": a.split, "shot": a.shot, "seed": a.seed,
               "images": n_img, **nov,
               "per_class_ap50": {str(c): float(res["ap"][c][0]) for c in range(len(res["ap"]))}}
    print(json.dumps(summary, indent=2))
    print(f"nAP50={nov['nAP50']:.2f} nAP75={nov['nAP75']:.2f} mAP={nov['mAP']:.2f}")

    os.makedirs(a.out, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.ckpt))[0] + "_eval"
    with open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary,
                   "detections": [{k: v.tolist() for k, v in d.items()} for d in dets]}, fh)
    print(f"[done] {os.path.join(a.out, tag + '.json')}")


if __name__ == "__main__":
    main()
