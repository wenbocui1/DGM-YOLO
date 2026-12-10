# -*- coding: utf-8 -*-
"""LWDPCB-YOLO detector.

    backbone -> neck -> shared stem -> prior head -> top-k routing
        -> DCBG refinement -> rescoring on the DCNv3-DH classification map

Box decoding is anchor free, with

    cx = ax + (2 sigma(tx) - 1) * 2s,   w = 8s * sigma(tw)

and likewise for cy and h; (ax, ay) is the cell centre and s the stride.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .assigner import match_one_to_one
from .backbone import build_backbone
from .dcbg import DCBG
from .dcnv3dh import DCNv3DH
from .neck import Neck
from ..losses.focal import sigmoid_focal_loss
from ..losses.sadf import SADFLoss


class PriorHead(nn.Module):
    """Initial prediction head: one box and one score vector per cell."""

    def __init__(self, c, num_classes):
        super().__init__()
        self.cls = nn.Conv2d(c, num_classes, 1)
        self.box = nn.Conv2d(c, 4, 1)
        nn.init.constant_(self.box.bias, 0.0)
        with torch.no_grad():
            self.box.bias[2:].fill_(-1.0)

    def forward(self, feats):
        return [self.cls(f) for f in feats], [self.box(f) for f in feats]


class LWDPCB(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.num_classes = cfg.get("num_classes", 6)
        self.imgsz = cfg.get("imgsz", 640)
        self.num_boxes = cfg.get("num_boxes", 100)
        self.strides = cfg.get("strides", (8, 16, 32))

        self.backbone = build_backbone(cfg)
        c3, c4, c5 = self.backbone.out_channels
        width = cfg.get("neck_width", 64)
        self.neck = Neck((c3, c4, c5), width)
        self.dyn = DCNv3DH(width, self.num_classes)
        self.prior = PriorHead(width, self.num_classes)
        self.dcbg = DCBG(cond_dim=width * 3, num_boxes=self.num_boxes,
                         inference_taus=cfg.get("inference_taus", (100, 75, 50, 25)))
        self.sadf = SADFLoss(lam=cfg.get("sadf_lambda", 1.0), mu=cfg.get("sadf_mu", 3.0))
        self.use_dcbg = cfg.get("use_dcbg", True)
        self.use_dyn = cfg.get("use_dyn", True)
        self.loss_weights = cfg.get("loss_weights", {"sadf": 1.0, "dcbg": 0.5})

    # ------------------------------------------------------------------
    def _decode(self, cls_maps, box_maps, feats):
        """Flatten the per-level predictions into boxes, scores and level ids."""
        boxes, scores, levels, cells = [], [], [], []
        for l, (cm, bm, f) in enumerate(zip(cls_maps, box_maps, feats)):
            b, _, h, w = cm.shape
            s = self.strides[l] / float(self.imgsz)
            gy, gx = torch.meshgrid(
                (torch.arange(h, device=cm.device) + 0.5) / h,
                (torch.arange(w, device=cm.device) + 0.5) / w,
                indexing="ij")
            t = bm.sigmoid()
            cx = gx.view(1, 1, h, w) + (2 * t[:, 0] - 1) * 2 * s
            cy = gy.view(1, 1, h, w) + (2 * t[:, 1] - 1) * 2 * s
            bw = 8 * s * t[:, 2]
            bh = 8 * s * t[:, 3]
            boxes.append(torch.stack([cx, cy, bw, bh], dim=1).flatten(2).transpose(1, 2))
            scores.append(cm.flatten(2).transpose(1, 2))
            levels.append(torch.full((b, h * w), l, dtype=torch.long, device=cm.device))
            cells.append(torch.arange(h * w, device=cm.device).view(1, -1).expand(b, h * w))
        return (torch.cat(boxes, 1), torch.cat(scores, 1),
                torch.cat(levels, 1), torch.cat(cells, 1))

    def _rescore(self, cls_maps, boxes, levels):
        """Sample the DCNv3-DH classification map at the refined centres."""
        b, k, _ = boxes.shape
        out = boxes.new_zeros(b, k, self.num_classes)
        for l, cm in enumerate(cls_maps):
            m = levels == l
            if not m.any():
                continue
            grid = torch.stack([2 * boxes[..., 0] - 1, 2 * boxes[..., 1] - 1], dim=-1)
            grid = grid[m].unsqueeze(1)                        # (B, 1, Km, 2)
            sampled = F.grid_sample(cm, grid, mode="bilinear",
                                    padding_mode="border", align_corners=False)
            out[m] = sampled.squeeze(2).transpose(1, 2)
        return out

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        feats = self.neck(p3, p4, p5)

        # both heads read the shared stem
        stem = [self.dyn.stem(f) for f in feats]
        if self.use_dyn:
            dyn_feats, cls_maps = self.dyn(stem)
        else:                                   # head branch disabled
            dyn_feats = stem
            cls_maps = [self.dyn.cls(f) for f in stem]
        prior_cls, prior_box = self.prior(stem)

        boxes, scores, levels, cells = self._decode(prior_cls, prior_box, feats)
        b = x.shape[0]
        k = min(self.num_boxes, scores.shape[1])
        conf = scores.sigmoid().max(dim=-1).values
        idx = torch.topk(conf, k, dim=1).indices                # (B, k)

        gather = lambda t: t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
        init_boxes = gather(boxes)
        init_scores = gather(scores)
        route_levels = gather(levels)

        if self.use_dcbg:
            cond = torch.cat([f.mean(dim=(2, 3)) for f in feats], dim=1)
            refined = self.dcbg.refine(init_boxes, cond)
        else:
            refined = init_boxes

        final_scores = self._rescore(cls_maps, refined, route_levels)
        return {"boxes": refined, "init_boxes": init_boxes,
                "scores": final_scores, "init_scores": init_scores,
                "levels": route_levels, "cells": gather(cells),
                "dense_boxes": boxes, "dense_scores": scores,
                "levels_dense": levels, "prior_cls": prior_cls,
                "prior_box": prior_box, "cond_feats": feats}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, x, score_thresh=0.05):
        out = self.forward(x)
        prob = out["scores"].sigmoid()
        conf, label = prob.max(dim=-1)
        res = []
        for i in range(x.shape[0]):
            keep = conf[i] >= score_thresh
            res.append({"boxes": out["boxes"][i][keep],
                        "scores": conf[i][keep],
                        "labels": label[i][keep]})
        return res

    # ------------------------------------------------------------------
    def training_loss(self, x, targets):
        """Total objective: first-pass, refined and denoising terms.

        targets: list of dicts with ``boxes`` (M,4) normalised centre form and
        ``labels`` (M,).
        """
        out = self.forward(x)
        b = x.shape[0]

        # ---- first-pass branch -----------------------------------------
        boxes_d, scores_d = out["dense_boxes"], out["dense_scores"]
        n_d = boxes_d.shape[1]
        tgt_cls = scores_d.new_zeros(b, n_d, self.num_classes)
        pos_prior = []
        for i in range(b):
            pi, gi = match_one_to_one(boxes_d[i], scores_d[i],
                                      targets[i]["labels"].to(x.device),
                                      targets[i]["boxes"].to(x.device))
            if pi.numel():
                tgt_cls[i, pi] = F.one_hot(targets[i]["labels"].to(x.device),
                                           self.num_classes).float()
                pos_prior.append((i, pi, gi, targets[i]["boxes"].to(x.device)))
        loss_cls_prior = sigmoid_focal_loss(scores_d, tgt_cls, reduction="sum") / max(b, 1)

        loss_box_prior = boxes_d.new_zeros(())
        for i, pi, gi, gt in pos_prior:
            loss_box_prior = loss_box_prior + self.sadf(boxes_d[i][pi], gt[gi], update_ema=False)
        loss_box_prior = loss_box_prior / max(len(pos_prior), 1)

        # ---- refined branch -------------------------------------------
        boxes_r, scores_r = out["boxes"], out["scores"]
        k = boxes_r.shape[1]
        tgt_r = scores_r.new_zeros(b, k, self.num_classes)
        pos_ref = []
        for i in range(b):
            pi, gi = match_one_to_one(boxes_r[i], scores_r[i],
                                      targets[i]["labels"].to(x.device),
                                      targets[i]["boxes"].to(x.device))
            if pi.numel():
                tgt_r[i, pi] = F.one_hot(targets[i]["labels"].to(x.device),
                                         self.num_classes).float()
                pos_ref.append((i, pi, gi, targets[i]["boxes"].to(x.device)))
        loss_cls_ref = sigmoid_focal_loss(scores_r, tgt_r, reduction="sum") / max(b, 1)

        loss_box_ref = boxes_r.new_zeros(())
        for i, pi, gi, gt in pos_ref:
            loss_box_ref = loss_box_ref + self.sadf(boxes_r[i][pi], gt[gi])
        loss_box_ref = loss_box_ref / max(len(pos_ref), 1)

        # ---- denoising term -------------------------------------------
        m_max = max(int(t["boxes"].shape[0]) for t in targets)
        pad = x.new_zeros(b, max(m_max, 1), 4)
        valid = x.new_zeros(b, max(m_max, 1), 1)
        for i, t in enumerate(targets):
            m = int(t["boxes"].shape[0])
            if m:
                pad[i, :m] = t["boxes"].to(x.device)
                valid[i, :m] = 1.0
        cond = torch.cat([f.mean(dim=(2, 3)) for f in out["cond_feats"]], dim=1)
        loss_dcbg = self.dcbg.training_loss(pad, cond, valid) if self.use_dcbg else x.new_zeros(())

        total = (loss_cls_prior + loss_box_prior + loss_cls_ref + loss_box_ref
                 + self.loss_weights["dcbg"] * loss_dcbg)
        return {"loss": total, "cls_prior": loss_cls_prior, "box_prior": loss_box_prior,
                "cls_ref": loss_cls_ref, "box_ref": loss_box_ref, "dcbg": loss_dcbg}
