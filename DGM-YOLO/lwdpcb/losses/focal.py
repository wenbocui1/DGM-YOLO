# -*- coding: utf-8 -*-
"""Sigmoid focal loss, gamma 2.0 and alpha 0.25."""
import torch
import torch.nn.functional as F


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0, reduction="sum"):
    """Binary focal loss over C sigmoid outputs.

    logits:  (N, C)
    targets: (N, C) in {0, 1}
    """
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    loss = ce * ((1.0 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    return loss


def soft_target_ce(logits, targets):
    """Cross-entropy against a one-hot target, used only by the loss ablation."""
    return F.cross_entropy(logits, targets.argmax(dim=-1))
