# -*- coding: utf-8 -*-
"""Export the support-set indices of every (split, shot, seed).

    python tools/export_support_list.py --data pku --root /path/PCB_DATASET \
        --shots 1 5 10 30 --out support_lists
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lwdpcb.config import load_splits
from lwdpcb.data.pcb import READERS
from lwdpcb.data.support import build_support_set, support_statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pku", choices=["pku", "deeppcb"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-dir", default="train")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10, 30])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="support_lists")
    a = ap.parse_args()

    items = READERS[a.data](a.root, a.split_dir)
    splits = load_splits()[a.data]["splits"]
    os.makedirs(a.out, exist_ok=True)

    for sname, spec in splits.items():
        for shot in a.shots:
            for seed in a.seeds:
                sup = build_support_set(items, spec["novel"], shot, seed=seed)
                stats = support_statistics(sup, spec["novel"])
                rec = {"dataset": a.data, "split": sname, "shot": shot, "seed": seed,
                       "novel": spec["novel"], "images": [s["image"] for s in sup],
                       "boxes": [s["boxes_xyxy"].tolist() for s in sup],
                       "counts": stats}
                name = f"{a.data}_s{sname}_{shot}shot_seed{seed}.json"
                with open(os.path.join(a.out, name), "w", encoding="utf-8") as fh:
                    json.dump(rec, fh, indent=2)
                print(f"[ok] {name} ({len(sup)} images, {stats})")


if __name__ == "__main__":
    main()
