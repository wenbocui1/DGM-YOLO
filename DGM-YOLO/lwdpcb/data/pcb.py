# -*- coding: utf-8 -*-
"""PKU-Market-PCB and DeepPCB readers.

XML rectangles in pixels in, normalised centre form out. Class order follows
``configs/splits.json``.
"""
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.boxops import xyxy_to_cxcywh

PKU_CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
DEEPPCB_CLASSES = ["open", "short", "mouse_bite", "spur", "spurious_copper", "pinhole"]


def _read_pku(root, split):
    """PKU annotations are VOC-style XML files next to the images."""
    items = []
    split_dir = os.path.join(root, split)
    ann_dir = os.path.join(split_dir, "Annotations")
    img_dir = os.path.join(split_dir, "images")
    for name in sorted(os.listdir(ann_dir)):
        if not name.endswith(".xml"):
            continue
        img_path = os.path.join(img_dir, name.replace(".xml", ".jpg"))
        if not os.path.exists(img_path):
            continue
        root_xml = ET.parse(os.path.join(ann_dir, name)).getroot()
        size = root_xml.find("size")
        w = float(size.find("width").text)
        h = float(size.find("height").text)
        boxes, labels = [], []
        for obj in root_xml.findall("object"):
            cls_name = obj.find("name").text.strip().lower().replace(" ", "_")
            if cls_name not in PKU_CLASSES:
                continue
            bb = obj.find("bndbox")
            boxes.append([float(bb.find("xmin").text), float(bb.find("ymin").text),
                          float(bb.find("xmax").text), float(bb.find("ymax").text)])
            labels.append(PKU_CLASSES.index(cls_name))
        items.append({"image": img_path, "boxes_xyxy": np.array(boxes, dtype=np.float32).reshape(-1, 4),
                      "labels": np.array(labels, dtype=np.int64), "size": (w, h)})
    return items


def _read_deeppcb(root, split):
    """DeepPCB ships one text file per image: x1 y1 x2 y2 class."""
    items = []
    img_dir = os.path.join(root, split)
    for name in sorted(os.listdir(img_dir)):
        if not name.lower().endswith((".jpg", ".png")):
            continue
        txt = os.path.join(img_dir, os.path.splitext(name)[0] + ".txt")
        img = cv2.imread(os.path.join(img_dir, name))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes, labels = [], []
        if os.path.exists(txt):
            with open(txt, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    boxes.append([float(v) for v in parts[:4]])
                    labels.append(int(parts[4]))
        items.append({"image": os.path.join(img_dir, name),
                      "boxes_xyxy": np.array(boxes, dtype=np.float32).reshape(-1, 4),
                      "labels": np.array(labels, dtype=np.int64), "size": (float(w), float(h))})
    return items


READERS = {"pku": _read_pku, "deeppcb": _read_deeppcb}
CLASS_SETS = {"pku": PKU_CLASSES, "deeppcb": DEEPPCB_CLASSES}


class PCBDataset(Dataset):
    def __init__(self, root, dataset="pku", split="train", imgsz=640,
                 classes=None, transform=None, items=None):
        self.root = root
        self.dataset = dataset
        self.imgsz = imgsz
        self.classes = classes or CLASS_SETS[dataset]
        self.items = items if items is not None else READERS[dataset](root, split)
        self.transform = transform
        if not self.items:
            raise FileNotFoundError(
                f"no annotated images under {os.path.join(root, split)}; "
                "see README for the expected layout")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        img = cv2.imread(it["image"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        boxes = it["boxes_xyxy"].copy()
        boxes[:, [0, 2]] *= self.imgsz / w0
        boxes[:, [1, 3]] *= self.imgsz / h0
        labels = it["labels"].copy()

        if self.transform is not None:
            img, boxes, labels = self.transform(img, boxes, labels)

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        if img.shape[1:] != (self.imgsz, self.imgsz):
            raise RuntimeError("transform changed the spatial size; keep it fixed for the graph")
        boxes_n = xyxy_to_cxcywh(boxes / float(self.imgsz))
        return {"image": img,
                "boxes": torch.from_numpy(boxes_n).float().reshape(-1, 4),
                "labels": torch.from_numpy(labels).long()}


def collate(batch):
    return {"image": torch.stack([b["image"] for b in batch]),
            "targets": [{"boxes": b["boxes"], "labels": b["labels"]} for b in batch]}
