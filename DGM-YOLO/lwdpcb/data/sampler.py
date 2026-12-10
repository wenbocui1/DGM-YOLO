# -*- coding: utf-8 -*-
"""Balanced batch sampling.

Holds a fixed base:novel image ratio per batch whatever the size of the two
sources.
"""
import numpy as np
from torch.utils.data import Sampler


class BalancedBatchSampler(Sampler):
    def __init__(self, base_indices, novel_indices, batch_size=8, ratio=(1, 1),
                 seed=0, drop_last=True):
        self.base = list(base_indices)
        self.novel = list(novel_indices)
        if not self.base or not self.novel:
            raise ValueError("both sources must be non-empty for balanced sampling")
        self.batch_size = batch_size
        self.ratio = ratio
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def _draw(self, pool, n, rng):
        if n <= len(pool):
            return list(rng.choice(pool, size=n, replace=False))
        out = []
        while len(out) < n:
            out.extend(rng.permutation(pool).tolist())
        return out[:n]

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        nb, nn_ = self.ratio
        per = nb + nn_
        n_batch = min(len(self.base) * per // (nb * self.batch_size),
                      len(self.novel) * per // (nn_ * self.batch_size))
        if n_batch == 0:
            raise ValueError("the smaller source cannot fill a single balanced batch")
        for _ in range(n_batch):
            take_b = self.batch_size * nb // per
            take_n = self.batch_size - take_b
            yield (self._draw(self.base, take_b, rng)
                   + self._draw(self.novel, take_n, rng))

    def __len__(self):
        nb, nn_ = self.ratio
        per = nb + nn_
        return min(len(self.base) * per // (nb * self.batch_size),
                   len(self.novel) * per // (nn_ * self.batch_size))

    def set_epoch(self, epoch):
        self.epoch = epoch


def split_indices(items, base_classes, novel_classes):
    """Split image indices by the classes they carry.

    An image with at least one novel annotation belongs to the novel source;
    the remaining annotated images form the base source.  Images that carry
    both kinds are counted once, on the novel side, so that the novel stream
    does not under-sample the few instances available.
    """
    base_set, novel_set = set(map(int, base_classes)), set(map(int, novel_classes))
    base_idx, novel_idx = [], []
    for i, it in enumerate(items):
        labs = set(int(l) for l in it["labels"])
        if labs & novel_set:
            novel_idx.append(i)
        elif labs & base_set:
            base_idx.append(i)
    return base_idx, novel_idx
