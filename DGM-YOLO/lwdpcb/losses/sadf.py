# -*- coding: utf-8 -*-
"""SADF regression loss, Eqs. (12)--(15).

    h_w = 2 h_gt / (h_gt + w_gt),   w_w = 2 w_gt / (h_gt + w_gt)
    beta = L_IoU^* / mean(L_IoU)
    gamma = beta^2 / (lambda * mu^(beta - lambda))
    R_pos = exp( (h_w (cx - cx_gt)^2 + w_w (cy - cy_gt)^2) / (w_c^2 + h_c^2)^* )
    L_SADF = gamma * R_pos * L_IoU

Boxes are (cx, cy, w, h). The height coefficient weights the horizontal offset and
the width coefficient the vertical one. Both starred terms sit under stop-gradient.
"""
import torch
import torch.nn as nn

from ..utils.boxops import enclosing_wh, iou_cxcywh


def shape_weights(gt):
    """Return (h_w, w_w), the coefficients of the horizontal and vertical offsets.

    For a box of size (w, h), h_w = 2h/(w+h) grows with the height, so a tall
    box is penalised more along x; w_w = 2w/(w+h) does the converse.  The two
    weights sum to two and are equal for a square box.
    """
    w_gt, h_gt = gt[..., 2], gt[..., 3]
    denom = (w_gt + h_gt).clamp(min=1e-6)
    return 2.0 * h_gt / denom, 2.0 * w_gt / denom


class SADFLoss(nn.Module):
    def __init__(self, lam=1.0, mu=3.0, ema_decay=0.99):
        super().__init__()
        self.lam = lam
        self.mu = mu
        self.ema_decay = ema_decay
        self.register_buffer("ema_iou_loss", torch.tensor(1.0))

    @torch.no_grad()
    def _update_ema(self, value):
        self.ema_iou_loss.mul_(self.ema_decay).add_(value.detach() * (1.0 - self.ema_decay))

    def forward(self, pred, gt, update_ema=True, reduction="mean"):
        """pred, gt: (N, 4) normalised centre boxes, paired one to one."""
        iou = iou_cxcywh(pred, gt).diagonal()
        l_iou = 1.0 - iou
        if update_ema and l_iou.numel() > 0:
            self._update_ema(l_iou.mean())
        beta = l_iou.detach() / self.ema_iou_loss.clamp(min=1e-6)
        gamma = beta ** 2 / (self.lam * self.mu ** (beta - self.lam))

        h_w, w_w = shape_weights(gt)          # h_w on dx, w_w on dy

        with torch.no_grad():
            w_c, h_c = enclosing_wh(pred, gt)
            norm = (w_c ** 2 + h_c ** 2).clamp(min=1e-6)

        dx = pred[..., 0] - gt[..., 0]
        dy = pred[..., 1] - gt[..., 1]
        r_pos = torch.exp((h_w * dx ** 2 + w_w * dy ** 2) / norm)
        loss = gamma * r_pos * l_iou
        return loss.mean() if reduction == "mean" else loss
