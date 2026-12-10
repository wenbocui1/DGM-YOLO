# -*- coding: utf-8 -*-
"""Dataset, support-set, sampler and augmentation utilities.

Lazy re-exports keep ``lwdpcb.data.support`` importable without OpenCV.
"""

_MAP = {
    "PCBDataset": ("pcb", "PCBDataset"),
    "collate": ("pcb", "collate"),
    "PKU_CLASSES": ("pcb", "PKU_CLASSES"),
    "DEEPPCB_CLASSES": ("pcb", "DEEPPCB_CLASSES"),
    "build_support_set": ("support", "build_support_set"),
    "support_statistics": ("support", "support_statistics"),
    "BalancedBatchSampler": ("sampler", "BalancedBatchSampler"),
    "split_indices": ("sampler", "split_indices"),
    "Compose": ("augment", "Compose"),
    "RandomHFlip": ("augment", "RandomHFlip"),
    "ColorJitter": ("augment", "ColorJitter"),
    "mosaic4": ("augment", "mosaic4"),
    "mixup": ("augment", "mixup"),
    "EpisodeDataset": ("episodes", "EpisodeDataset"),
    "episode_collate": ("episodes", "episode_collate"),
}

__all__ = list(_MAP)


def __getattr__(name):
    if name in _MAP:
        mod, attr = _MAP[name]
        import importlib
        return getattr(importlib.import_module("." + mod, __name__), attr)
    raise AttributeError(name)
