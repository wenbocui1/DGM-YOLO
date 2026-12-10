# -*- coding: utf-8 -*-
"""One-to-one assignment.

Minimum-cost bipartite matching between predictions and ground-truth boxes, cost
being the classification cost at the label plus 1 - IoU, solved with the Hungarian
algorithm on the top-k predictions of the image.
"""
import numpy as np
import torch

from ..utils.boxops import iou_cxcywh


def _hungarian(cost):
    """Minimum-cost assignment for an (n, m) cost matrix with n <= m.

    Returns ``assign`` of length n, ``assign[i]`` being the column matched to
    row i.  Classic O(n^2 m) shortest augmenting path formulation.
    """
    n, m = cost.shape
    assert n <= m, "pad the cost matrix so that rows <= columns"
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assign[p[j] - 1] = j - 1
    return assign


@torch.no_grad()
def match_one_to_one(boxes, scores, labels_gt, boxes_gt, topk=20, cls_weight=1.0):
    """Match ground-truth boxes to predictions of one image.

    boxes:      (N, 4) normalised centre boxes of every prediction
    scores:     (N, C) class logits
    labels_gt:  (K,) ground-truth labels
    boxes_gt:   (K, 4) ground-truth boxes
    Returns (pred_idx, gt_idx), both of length K when K > 0.
    """
    if boxes_gt.numel() == 0:
        return (torch.zeros(0, dtype=torch.long, device=boxes.device),
                torch.zeros(0, dtype=torch.long, device=boxes.device))

    k = min(topk, boxes.shape[0])
    cand = torch.topk(scores.max(dim=-1).values, k).indices
    b = boxes[cand]
    prob = scores[cand].softmax(dim=-1)
    iou = iou_cxcywh(b[:, None, :], boxes_gt[None, :, :])          # (k, K)
    cls_cost = -prob[:, labels_gt]                                  # (k, K)
    cost = (cls_weight * cls_cost + (1.0 - iou)).transpose(0, 1)    # (K, k)

    k_gt = boxes_gt.shape[0]
    if k_gt > k:                      # pad columns so rows <= columns
        pad = torch.full((k_gt, k_gt - k), 10.0, device=boxes.device)
        cost = torch.cat([cost, pad], dim=1)

    rows = _hungarian(cost.detach().cpu().numpy().astype(np.float64))
    pred_idx, gt_idx = [], []
    for i, j in enumerate(rows):
        if 0 <= j < k:
            pred_idx.append(int(cand[j]))
            gt_idx.append(i)
    return (torch.tensor(pred_idx, dtype=torch.long, device=boxes.device),
            torch.tensor(gt_idx, dtype=torch.long, device=boxes.device))
