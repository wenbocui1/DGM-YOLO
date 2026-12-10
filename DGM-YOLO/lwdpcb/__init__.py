# -*- coding: utf-8 -*-
"""LWDPCB-YOLO: progressive frequency-preserved refinement for few-shot PCB defects.

Imports are lazy, so configuration, splits and analysis tools work without torch.
"""

__all__ = ["LWDPCB", "load_config", "build_model", "load_splits"]
__version__ = "1.0.0"


def __getattr__(name):
    if name in {"LWDPCB", "load_config", "build_model", "load_splits"}:
        from . import config as _cfg
        if name == "LWDPCB":
            from .models.detector import LWDPCB
            return LWDPCB
        return getattr(_cfg, name)
    raise AttributeError(name)
