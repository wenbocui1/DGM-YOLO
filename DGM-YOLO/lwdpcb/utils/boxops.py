# -*- coding: utf-8 -*-
"""Box conversions and IoU in normalised centre form.

Coordinates are divided by the image size; pixel space is used only where an IoU
needs absolute areas.
"""
import torch


def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


def iou_cxcywh(a, b, eps=1e-9):
    """Pairwise IoU between two sets of normalised centre boxes.

    a: (..., N, 4), b: (..., M, 4) -> (..., N, M)
    """
    ax1, ay1, ax2, ay2 = cxcywh_to_xyxy(a).unbind(-1)
    bx1, by1, bx2, by2 = cxcywh_to_xyxy(b).unbind(-1)
    ax1, ay1, ax2, ay2 = (t.unsqueeze(-1) for t in (ax1, ay1, ax2, ay2))
    bx1, by1, bx2, by2 = (t.unsqueeze(-2) for t in (bx1, by1, bx2, by2))
    iw = (torch.minimum(ax2, bx2) - torch.maximum(ax1, bx1)).clamp(min=0)
    ih = (torch.minimum(ay2, by2) - torch.maximum(ay1, by1)).clamp(min=0)
    inter = iw * ih
    area_a = (ax2 - ax1).clamp(min=0) * (ay2 - ay1).clamp(min=0)
    area_b = (bx2 - bx1).clamp(min=0) * (by2 - by1).clamp(min=0)
    union = area_a + area_b - inter
    return inter / union.clamp(min=eps)


def enclosing_wh(pred, gt):
    """Side lengths of the minimum box enclosing a prediction and its target."""
    px1, py1, px2, py2 = cxcywh_to_xyxy(pred).unbind(-1)
    gx1, gy1, gx2, gy2 = cxcywh_to_xyxy(gt).unbind(-1)
    wc = torch.maximum(px2, gx2) - torch.minimum(px1, gx1)
    hc = torch.maximum(py2, gy2) - torch.minimum(py1, gy1)
    return wc, hc


def clip_boxes(b, lo=0.0, hi=1.0):
    """Clamp to the image, keeping w and h positive."""
    b = b.clone()
    half_w = (b[..., 2] / 2).clamp(min=1e-6)
    half_h = (b[..., 3] / 2).clamp(min=1e-6)
    b[..., 2] = (2 * half_w).clamp(min=1e-6, max=hi - lo)
    b[..., 3] = (2 * half_h).clamp(min=1e-6, max=hi - lo)
    b[..., 0] = b[..., 0].clamp(min=lo + half_w, max=hi - half_w)
    b[..., 1] = b[..., 1].clamp(min=lo + half_h, max=hi - half_h)
    return b
