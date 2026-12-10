# -*- coding: utf-8 -*-
"""Configuration loading.

``configs/full.yaml`` and ``configs/baseline.yaml`` instantiate two separate
graphs: the baseline is the upstream YOLO26-N detector from its own definition,
not this model with branches switched off.
"""
import copy
import json
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_DIR = os.path.join(os.path.dirname(HERE), "configs")


def load_config(name="full", path=None, **overrides):
    if path is None:
        path = os.path.join(CFG_DIR, name if name.endswith(".yaml") else name + ".yaml")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg.update(overrides)
    return cfg


def load_splits(path=None):
    path = path or os.path.join(CFG_DIR, "splits.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_model(cfg, pretrained_backbone=None):
    from .models.detector import LWDPCB

    cfg = copy.deepcopy(cfg)
    model = LWDPCB(cfg)
    if pretrained_backbone:
        state = load_backbone_state(pretrained_backbone, model)
        model.backbone.load_state_dict(state, strict=False)
    return model


def load_backbone_state(path, model):
    """Read a checkpoint and keep the entries that belong to the backbone."""
    import torch

    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    own = model.backbone.state_dict()
    out = {}
    for k, v in state.items():
        key = k.split("backbone.", 1)[-1] if "backbone." in k else k
        if key in own and own[key].shape == v.shape:
            out[key] = v
    return out
