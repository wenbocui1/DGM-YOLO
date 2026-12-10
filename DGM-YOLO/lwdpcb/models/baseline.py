# -*- coding: utf-8 -*-
"""Upstream YOLO26-N detector, instantiated from its own model definition.

Parameters, FLOPs and latency therefore cover the head it ships with.
"""
import os


def build_baseline(cfg, yaml_name="yolo26n.yaml"):
    """Return the upstream detection model, or raise a clear error."""
    try:
        from ultralytics.nn.tasks import DetectionModel
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "the baseline needs the pinned ultralytics build listed in "
            "configs/env.lock; install it with `pip install -r requirements.txt`"
        ) from exc

    yaml_path = os.path.join(os.path.dirname(__import__("ultralytics").__file__),
                             "cfg", "models", "26", yaml_name)
    if not os.path.exists(yaml_path):
        yaml_path = yaml_name
    model = DetectionModel(yaml_path, ch=3, nc=cfg.get("num_classes", 6), verbose=False)
    weights = cfg.get("backbone", {}).get("weights")
    if weights and os.path.exists(weights):
        from ultralytics.nn.tasks import attempt_load_one_weight
        ckpt, _ = attempt_load_one_weight(weights)
        model.load_state_dict(ckpt.model.state_dict(), strict=False)
    return model
