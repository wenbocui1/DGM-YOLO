# -*- coding: utf-8 -*-
"""FSOD episode reader.

A manifest is a JSON list of episodes:

    [{"support": [{"image": "...", "boxes_xyxy": [[..]], "labels": [0]}],
      "query":   [ ... ]}, ...]

``tools/make_episode_manifest.py`` builds one from ``JPEGImages`` and VOC-style
``Annotations``.
"""
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.boxops import xyxy_to_cxcywh


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("episodes", [])
    return data


class EpisodeDataset(Dataset):
    """Yields one episode per index; the sampler decides the order."""

    def __init__(self, manifest_path, imgsz=640, n_way=5, k_shot=5, q_query=10,
                 seed=0):
        self.episodes = load_manifest(manifest_path)
        if not self.episodes:
            raise ValueError(f"empty episode manifest: {manifest_path}")
        self.imgsz = imgsz
        self.n_way, self.k_shot, self.q_query = n_way, k_shot, q_query
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.episodes)

    def _load(self, rec):
        img = cv2.imread(rec["image"])
        if img is None:
            raise FileNotFoundError(rec["image"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        boxes = np.asarray(rec["boxes_xyxy"], dtype=np.float32).reshape(-1, 4).copy()
        boxes[:, [0, 2]] *= self.imgsz / w0
        boxes[:, [1, 3]] *= self.imgsz / h0
        return (torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                xyxy_to_cxcywh(boxes / float(self.imgsz)),
                np.asarray(rec["labels"], dtype=np.int64))

    def __getitem__(self, idx):
        ep = self.episodes[idx]
        sup, que = [], []
        for rec in ep["support"][: max(self.n_way * self.k_shot, 1)]:
            sup.append(self._load(rec))
        for rec in ep["query"][: max(self.q_query, 1)]:
            que.append(self._load(rec))
        return {"support": sup, "query": que}


def episode_collate(batch):
    """Flatten the query sets of the batch; support sets stay as lists."""
    ep = batch[0]
    images = torch.stack([q[0] for q in ep["query"]])
    targets = [{"boxes": torch.from_numpy(q[1]).float(),
                "labels": torch.from_numpy(q[2]).long()} for q in ep["query"]]
    return {"image": images, "targets": targets, "support": ep["support"]}
