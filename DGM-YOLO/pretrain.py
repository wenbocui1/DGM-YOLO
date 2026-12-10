# -*- coding: utf-8 -*-
"""Episodic pre-training on FSOD.

SGD, momentum 0.9, weight decay 1e-4, batch 8; three stages of 14K / 12K / 10K
iterations at 5e-3 / 5e-4 / 5e-5. Reads an episode manifest built by
``tools/make_episode_manifest.py``; FSOD images are not redistributed here.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from lwdpcb.config import load_config, build_model
from lwdpcb.data.episodes import EpisodeDataset, episode_collate


STAGES = [(14000, 5e-3), (12000, 5e-4), (10000, 5e-5)]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="full")
    p.add_argument("--episodes", required=True, help="episode manifest (JSON)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="one iteration per stage")
    return p.parse_args()


def main():
    a = parse()
    set_seed(a.seed)
    cfg = load_config(a.config, imgsz=a.imgsz)
    model = build_model(cfg).to(a.device)

    ds = EpisodeDataset(a.episodes, imgsz=a.imgsz, seed=a.seed)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=2,
                        collate_fn=episode_collate)
    opt = torch.optim.SGD(model.parameters(), lr=STAGES[0][1], momentum=0.9,
                          weight_decay=1e-4, nesterov=True)

    history = []
    for iters, lr in STAGES:
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        seen, agg = 0, {}
        for batch in loader:
            x = batch["image"].to(a.device)
            tg = [{"boxes": t["boxes"].to(a.device), "labels": t["labels"].to(a.device)}
                  for t in batch["targets"]]
            losses = model.training_loss(x, tg)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            seen += 1
            if seen % 100 == 0:
                print(f"[lr {lr:g} iter {seen}] " + " ".join(
                    f"{k}={v / 100:.4f}" for k, v in agg.items()))
                history.append({"lr": lr, "iter": seen,
                                **{k: v / 100 for k, v in agg.items()}})
                agg = {}
            if seen >= iters or (a.dry_run and seen >= 1):
                break
        print(f"[stage done] lr {lr:g}, {seen} iterations")

    os.makedirs(a.out, exist_ok=True)
    tag = f"pretrain_seed{a.seed}"
    torch.save({"model": model.state_dict(), "cfg": cfg,
                "stages": [s[0] for s in STAGES]},
               os.path.join(a.out, tag + ".pt"))
    with open(os.path.join(a.out, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump({"episodes": a.episodes, "seed": a.seed, "history": history}, fh, indent=2)
    print(f"[done] {os.path.join(a.out, tag + '.pt')}")


if __name__ == "__main__":
    main()
