# -*- coding: utf-8 -*-
"""Batch augmentation: horizontal flip, colour jitter, mosaic, mixup.

Operates on numpy arrays with boxes in resized pixel coordinates and keeps the
configured input size, which level assignment and the normalised box frame assume.
"""
import random

import cv2
import numpy as np
import torch


class Compose:
    def __init__(self, ops):
        self.ops = list(ops)

    def __call__(self, img, boxes, labels):
        for op in self.ops:
            img, boxes, labels = op(img, boxes, labels)
        return img, boxes, labels


class RandomHFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, boxes, labels):
        if random.random() >= self.p or boxes.size == 0:
            return img, boxes, labels
        w = img.shape[1]
        img = np.ascontiguousarray(img[:, ::-1])
        boxes = boxes.copy()
        x1 = boxes[:, 0].copy()
        boxes[:, 0] = w - boxes[:, 2]
        boxes[:, 2] = w - x1
        return img, boxes, labels


class ColorJitter:
    """Brightness, contrast, saturation and hue, the four terms of Section 4.1."""

    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5):
        self.b, self.c, self.s, self.h, self.p = brightness, contrast, saturation, hue, p

    def __call__(self, img, boxes, labels):
        if random.random() >= self.p:
            return img, boxes, labels
        f = img.astype(np.float32) / 255.0
        if self.b:
            f *= 1.0 + random.uniform(-self.b, self.b)
        if self.c:
            m = f.mean()
            f = (f - m) * (1.0 + random.uniform(-self.c, self.c)) + m
        if self.s:
            g = f.mean(axis=2, keepdims=True)
            f = (f - g) * (1.0 + random.uniform(-self.s, self.s)) + g
        if self.h:
            hsv = cv2.cvtColor(np.clip(f, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-self.h, self.h) * 180.0) % 180.0
            f = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        img = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        return img, boxes, labels


def mosaic4(samples, imgsz, center_jitter=0.1):
    """Assemble four samples on one canvas, dropping boxes cut by the seams.

    samples: list of (img, boxes, labels) with boxes in ``imgsz`` pixels.
    """
    if len(samples) < 4:
        return samples[0]
    canvas = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    half = imgsz // 2
    jx = int(imgsz * center_jitter * random.uniform(-1, 1))
    jy = int(imgsz * center_jitter * random.uniform(-1, 1))
    cx, cy = half + jx, half + jy
    out_boxes, out_labels = [], []
    for k, (img, boxes, labels) in enumerate(samples[:4]):
        h, w = img.shape[:2]
        if k == 0:
            x0, y0, x1, y1 = 0, 0, cx, cy
        elif k == 1:
            x0, y0, x1, y1 = cx, 0, imgsz, cy
        elif k == 2:
            x0, y0, x1, y1 = 0, cy, cx, imgsz
        else:
            x0, y0, x1, y1 = cx, cy, imgsz, imgsz
        tile = cv2.resize(img, (max(x1 - x0, 1), max(y1 - y0, 1)))
        canvas[y0:y1, x0:x1] = tile
        if boxes.size == 0:
            continue
        sx, sy = (x1 - x0) / w, (y1 - y0) / h
        b = boxes.copy()
        b[:, [0, 2]] = b[:, [0, 2]] * sx + x0
        b[:, [1, 3]] = b[:, [1, 3]] * sy + y0
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, imgsz)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, imgsz)
        keep = (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)
        out_boxes.append(b[keep])
        out_labels.append(labels[keep])
    if out_boxes:
        return canvas, np.concatenate(out_boxes), np.concatenate(out_labels)
    return canvas, np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)


def mixup(batch, alpha=0.2):
    """Beta(alpha, alpha) convex combination of two batches.

    Boxes and labels of the two images are concatenated, which is the usual
    treatment for detection mixup: the loss sees the union of the two sets.
    """
    if len(batch["targets"]) < 2:
        return batch
    lam = float(np.random.beta(alpha, alpha))
    img = batch["image"]
    idx = torch.roll(torch.arange(len(img)), shifts=1)
    batch["image"] = lam * img + (1.0 - lam) * img[idx]
    batch["targets"] = [{"boxes": torch.cat([batch["targets"][i]["boxes"],
                                             batch["targets"][idx[i]]["boxes"]], dim=0),
                         "labels": torch.cat([batch["targets"][i]["labels"],
                                              batch["targets"][idx[i]]["labels"]], dim=0)}
                        for i in range(len(img))]
    return batch
