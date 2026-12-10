# -*- coding: utf-8 -*-
"""k-shot support set.

Exactly k boxes per novel class, and only those k reach the loader. The draw is
deterministic given the seed.
"""
import numpy as np


def _instances(items, cls):
    """All (item index, box index) pairs of one class, in a stable order."""
    out = []
    for i, it in enumerate(items):
        for j, lab in enumerate(it["labels"]):
            if int(lab) == int(cls):
                out.append((i, j))
    return out


def build_support_set(items, novel_classes, k, seed=0):
    """Return a list of samples with exactly k boxes per novel class.

    items:    list of dicts with ``boxes_xyxy`` and ``labels``
    novel:    class indices treated as novel for the current split
    """
    rng = np.random.RandomState(seed)
    keep = {}
    for cls in novel_classes:
        pool = _instances(items, cls)
        if len(pool) < k:
            raise ValueError(f"class {cls} has {len(pool)} instances, cannot draw {k}")
        order = rng.permutation(len(pool))[:k]
        for idx in sorted(order):
            i, j = pool[idx]
            keep.setdefault(i, []).append(j)

    out = []
    for i in sorted(keep):
        it = items[i]
        sel = sorted(keep[i])
        out.append({"image": it["image"],
                    "boxes_xyxy": it["boxes_xyxy"][sel],
                    "labels": it["labels"][sel],
                    "size": it["size"]})
    return out


def support_statistics(support, novel_classes):
    """Counts per class, used by the tests and by the training log."""
    counts = {int(c): 0 for c in novel_classes}
    for s in support:
        for lab in s["labels"]:
            counts[int(lab)] = counts.get(int(lab), 0) + 1
    return counts
