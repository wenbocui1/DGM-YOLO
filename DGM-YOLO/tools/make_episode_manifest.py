# -*- coding: utf-8 -*-
"""Build an episode manifest for the pre-training stage.

    python tools/make_episode_manifest.py --root /path/FSOD \
        --n-way 5 --k-shot 5 --q-query 10 --episodes 2000 --out fsod_episodes.json

Expects ``JPEGImages`` and VOC-style ``Annotations``.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np


def scan(root):
    ann_dir = os.path.join(root, "Annotations")
    img_dir = os.path.join(root, "JPEGImages")
    per_class = {}
    for name in sorted(os.listdir(ann_dir)):
        if not name.endswith(".xml"):
            continue
        stem = os.path.splitext(name)[0]
        img = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(img_dir, stem + ext)
            if os.path.exists(p):
                img = p
                break
        if img is None:
            continue
        root_xml = ET.parse(os.path.join(ann_dir, name)).getroot()
        objs = {}
        for o in root_xml.findall("object"):
            cls = o.find("name").text.strip()
            bb = o.find("bndbox")
            box = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            objs.setdefault(cls, []).append(box)
        for cls, boxes in objs.items():
            per_class.setdefault(cls, []).append({"image": img,
                                                  "boxes_xyxy": boxes,
                                                  "labels": [cls]})
    return per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--q-query", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fsod_episodes.json")
    a = ap.parse_args()

    per_class = scan(a.root)
    classes = sorted(per_class)
    print(f"[info] {len(classes)} categories, "
          f"{sum(len(v) for v in per_class.values())} annotated instances")
    need = a.k_shot + a.q_query
    usable = [c for c in classes if len(per_class[c]) >= need]
    if len(usable) < a.n_way:
        raise SystemExit(f"only {len(usable)} categories have {need} instances")

    rng = np.random.RandomState(a.seed)
    episodes = []
    for _ in range(a.episodes):
        cats = rng.choice(usable, size=a.n_way, replace=False)
        sup, que = [], []
        for c in cats:
            pool = per_class[c]
            pick = rng.permutation(len(pool))
            for idx in pick[: a.k_shot]:
                rec = pool[idx]
                sup.append({"image": rec["image"], "boxes_xyxy": rec["boxes_xyxy"],
                            "labels": [int(np.where(np.array(classes) == c)[0][0])]})
            for idx in pick[a.k_shot: a.k_shot + a.q_query]:
                rec = pool[idx]
                que.append({"image": rec["image"], "boxes_xyxy": rec["boxes_xyxy"],
                            "labels": [int(np.where(np.array(classes) == c)[0][0])]})
        episodes.append({"support": sup, "query": que})

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"classes": classes, "episodes": episodes}, fh)
    print(f"[done] {len(episodes)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
