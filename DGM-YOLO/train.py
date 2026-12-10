# -*- coding: utf-8 -*-
"""k-shot fine-tuning.

Backbone frozen; AdamW at 1e-3, weight decay 5e-4, cosine annealing, 300 epochs,
batch 16 with a 1:1 base/novel ratio. One run, one JSON record under ``runs/``.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lwdpcb.config import load_config, load_splits, build_model
from lwdpcb.data.pcb import PCBDataset, collate, READERS
from lwdpcb.data.support import build_support_set, support_statistics
from lwdpcb.data.sampler import BalancedBatchSampler, split_indices
from lwdpcb.data.augment import Compose, RandomHFlip, ColorJitter


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="full")
    p.add_argument("--data", default="pku", choices=["pku", "deeppcb"])
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="3", choices=["1", "2", "3"])
    p.add_argument("--shot", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--init", default=None, help="checkpoint from pretrain.py")
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    a = parse()
    set_seed(a.seed)
    cfg = load_config(a.config, imgsz=a.imgsz)
    spec = load_splits()[a.data]["splits"][a.split]
    novel = spec["novel"]
    print(f"[info] {a.data} split {a.split}: novel {novel}, {a.shot}-shot, seed {a.seed}")

    items = READERS[a.data](a.root, "train")
    support = build_support_set(items, novel, a.shot, seed=a.seed)
    stats = support_statistics(support, novel)
    if any(v != a.shot for v in stats.values()):
        raise RuntimeError(f"support set is not strictly {a.shot}-shot: {stats}")
    print(f"[info] support: {len(support)} images, per class {stats}")

    base_idx_all, _ = split_indices(items, spec["base"], novel)
    base_only = [items[i] for i in base_idx_all if not (set(int(l) for l in items[i]["labels"]) & set(novel))]
    combined = support + base_only
    novel_ids = list(range(len(support)))
    base_ids = list(range(len(support), len(combined)))

    tf = Compose([RandomHFlip(0.5), ColorJitter(0.2, 0.2, 0.2, 0.02, p=0.5)])
    ds = PCBDataset(a.root, dataset=a.data, split="train", imgsz=a.imgsz,
                    transform=tf, items=combined)
    sampler = BalancedBatchSampler(base_ids, novel_ids, batch_size=a.batch_size,
                                   ratio=(1, 1), seed=a.seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=collate)

    model = build_model(cfg).to(a.device)
    if a.init and os.path.exists(a.init):
        ckpt = torch.load(a.init, map_location="cpu")
        model.load_state_dict(ckpt.get("model", ckpt), strict=False)
        print(f"[info] initialised from {a.init}")

    for p in model.backbone.parameters():          # frozen in this stage
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs,
                                                       eta_min=a.lr * 0.01)

    history = []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        model.backbone.eval()                      # frozen: keep BN statistics fixed
        sampler.set_epoch(ep)
        agg, n = {}, 0
        for batch in loader:
            x = batch["image"].to(a.device)
            tg = [{"boxes": t["boxes"].to(a.device), "labels": t["labels"].to(a.device)}
                  for t in batch["targets"]]
            losses = model.training_loss(x, tg)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            n += 1
        sched.step()
        rec = {k: v / max(n, 1) for k, v in agg.items()}
        rec["epoch"] = ep
        history.append(rec)
        if ep % 20 == 0 or ep == a.epochs - 1:
            print(f"[ep {ep:03d}] " + " ".join(
                f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"))

    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.data}_s{a.split}_{a.shot}shot_seed{a.seed}"
    torch.save({"model": model.state_dict(), "cfg": cfg, "novel": novel,
                "shot": a.shot, "seed": a.seed}, os.path.join(a.out, tag + ".pt"))
    with open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"dataset": a.data, "split": a.split, "novel": novel,
                   "shot": a.shot, "seed": a.seed, "support_stats": stats,
                   "support_images": [s["image"] for s in support],
                   "minutes": (time.time() - t0) / 60.0,
                   "history": history}, fh, indent=2)
    print(f"[done] {tag}")


if __name__ == "__main__":
    main()
