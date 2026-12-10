# -*- coding: utf-8 -*-
"""Detection metrics.

Per-class AP at a single IoU threshold, the mean over 0.50:0.05:0.95, and the
novel-class aggregates nAP50, nAP75 and mAP. Matching is greedy per image, one
ground truth per prediction.
"""
import numpy as np


def _match_image(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, iou_thr):
    """Greedy matching of one image; returns per-prediction TP flags."""
    tp = np.zeros(len(pred_scores), dtype=np.float64)
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return tp
    order = np.argsort(-pred_scores)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for i in order:
        same = np.where(gt_labels == pred_labels[i])[0]
        if same.size == 0:
            continue
        ious = _iou(pred_boxes[i], gt_boxes[same])
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr and not taken[same[j]]:
            taken[same[j]] = True
            tp[i] = 1.0
    return tp


def _iou(box, boxes):
    """IoU of one xyxy box with an (N,4) array of xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.clip(a + b - inter, 1e-9, None)


def average_precision(tp, n_gt, n_pred):
    """All-point interpolated AP from sorted TP flags."""
    if n_gt == 0:
        return float("nan")
    if n_pred == 0:
        return 0.0
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.clip(ctp + cfp, 1e-9, None)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(detections, ground_truth, num_classes, iou_thresholds=None):
    """Compute AP per class and threshold.

    detections:    list per image of dict(boxes xyxy, scores, labels)
    ground_truth:  list per image of dict(boxes xyxy, labels)
    Returns dict with ``ap`` (C x T), ``map``, ``ap50`` and ``ap75``.
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 0.951, 0.05)
    ap = np.full((num_classes, len(iou_thresholds)), np.nan)

    for ti, thr in enumerate(iou_thresholds):
        for c in range(num_classes):
            scores, tps = [], []
            n_gt = sum(int((gt["labels"] == c).sum()) for gt in ground_truth)
            if n_gt == 0:
                continue
            for det, gt in zip(detections, ground_truth):
                m = det["labels"] == c
                g = gt["labels"] == c
                if not m.any():
                    continue
                s = det["scores"][m]
                tp = _match_image(det["boxes"][m], s, det["labels"][m],
                                  gt["boxes"][g], gt["labels"][g], thr)
                scores.append(s)
                tps.append(tp)
            if not scores:            # class present, never predicted
                ap[c, ti] = 0.0
                continue
            s = np.concatenate(scores)
            t = np.concatenate(tps)
            order = np.argsort(-s)
            ap[c, ti] = average_precision(t[order], n_gt, len(s))

    valid = ~np.isnan(ap)
    out = {"ap": ap, "iou_thresholds": iou_thresholds}
    out["map"] = float(np.nanmean(ap[valid])) if valid.any() else float("nan")
    i50 = int(np.argmin(np.abs(iou_thresholds - 0.5)))
    i75 = int(np.argmin(np.abs(iou_thresholds - 0.75)))
    out["ap50"] = float(np.nanmean(ap[:, i50])) if valid.any() else float("nan")
    out["ap75"] = float(np.nanmean(ap[:, i75])) if valid.any() else float("nan")
    return out


def novel_metrics(result, novel_classes, name="nAP"):
    """Mean over novel classes only, the quantity reported in the tables."""
    ap = result["ap"][list(novel_classes)]
    i50 = int(np.argmin(np.abs(result["iou_thresholds"] - 0.5)))
    i75 = int(np.argmin(np.abs(result["iou_thresholds"] - 0.75)))
    return {f"{name}50": float(np.nanmean(ap[:, i50])),
            f"{name}75": float(np.nanmean(ap[:, i75])),
            "mAP": float(np.nanmean(ap))}
