# -*- coding: utf-8 -*-
"""DCBG: progressive candidate-box refinement, Eq. (10).

Training corrupts ground-truth boxes with beta in [1e-4, 0.02] and fits a shared
three-layer MLP to the injected noise, conditioned on pooled neck features and a
time embedding. Inference runs the deterministic DDIM subsequence
tau = (100, 75, 50, 25) with eta = 0 from the first-pass boxes.

Boxes stay normalised centre form throughout.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / max(half, 1))
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class DCBG(nn.Module):
    def __init__(self, cond_dim=64, hidden=256, t_dim=64, num_boxes=100,
                 T=1000, beta_start=1e-4, beta_end=0.02,
                 inference_taus=(100, 75, 50, 25)):
        super().__init__()
        self.T = T
        self.num_boxes = num_boxes
        self.inference_taus = tuple(inference_taus)

        betas = torch.linspace(beta_start, beta_end, T)
        abar = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("sqrt_abar", torch.sqrt(abar))
        self.register_buffer("sqrt_one_minus_abar", torch.sqrt(1.0 - abar))

        self.t_mlp = nn.Sequential(nn.Linear(t_dim, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden))
        self.cond_proj = nn.Linear(cond_dim, hidden)
        self.net = nn.Sequential(
            nn.Linear(4 + 2 * hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _gather(buf, t):
        return buf[t.view(-1)].view(-1, 1, 1)

    def q_sample(self, b0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(b0)
        return (self._gather(self.sqrt_abar, t) * b0
                + self._gather(self.sqrt_one_minus_abar, t) * noise), noise

    def predict_eps(self, b_t, cond, t):
        temb = self.t_mlp(sinusoidal_embedding(t, self.t_mlp[0].in_features))
        c = self.cond_proj(cond)
        n = b_t.shape[1]
        inp = torch.cat([b_t, c.unsqueeze(1).expand(-1, n, -1),
                         temb.unsqueeze(1).expand(-1, n, -1)], dim=-1)
        return self.net(inp)

    def training_loss(self, b_gt, cond, valid=None):
        """Smooth-L1 noise loss of Eq. (6), averaged over the valid boxes.

        b_gt: (B, M, 4) normalised centre boxes; ``valid`` marks the padded
        slots, which are excluded from the average rather than contributing a
        zero target.
        """
        if valid is None:
            valid = (b_gt[..., 2:3] > 0).float()
        t = torch.randint(0, self.T, (b_gt.shape[0],), device=b_gt.device)
        b_noisy, noise = self.q_sample(b_gt, t)
        eps = self.predict_eps(b_noisy, cond, t)
        err = F.smooth_l1_loss(eps, noise, reduction="none").sum(dim=-1, keepdim=True)
        return (err * valid).sum() / valid.sum().clamp(min=1.0)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def refine(self, b_init, cond):
        """Deterministic DDIM refinement over the inference subsequence."""
        b = b_init
        taus = self.inference_taus
        for i, tau in enumerate(taus):
            t = torch.full((b.shape[0],), tau, device=b.device, dtype=torch.long)
            eps = self.predict_eps(b, cond, t)
            b0 = (b - self._gather(self.sqrt_one_minus_abar, t) * eps) / self._gather(self.sqrt_abar, t)
            if i == len(taus) - 1:
                b = b0
            else:
                t_next = torch.full_like(t, taus[i + 1])
                b = (self._gather(self.sqrt_abar, t_next) * b0
                     + self._gather(self.sqrt_one_minus_abar, t_next) * eps)
        return b
