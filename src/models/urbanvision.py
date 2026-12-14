"""UrbanVision: reliability-gated fusion of tabular and image inputs, spatial graph
attention (GATv2) and a GRU over forecast cutoffs, with a persistence-anchored head:

    yhat_{i,t+1} = logistic( logit(y_latest) + Delta_hat_{i,t} )

The whole panel (all cutoff years, all NTAs) is one forward pass. The GRU runs
forward in time, so the state at cutoff t uses only snapshots <= t.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

EPS = 1e-3


@dataclass
class UVConfig:
    d_tab: int
    d_img: int
    hidden: int = 64
    dropout: float = 0.2
    use_tab: bool = True
    use_img: bool = True
    gate: bool = True              # reliability gate; False = plain sum with availability mask (concat-like)
    graph: bool = True
    gru: bool = True
    heads: int = 2
    modality_dropout: float = 0.2  # training only: drop the image modality per node-year
    img_mode: str = "level"        # level: latest flight; change: latest minus previous flight; both


class AttnPool(nn.Module):
    """alpha = softmax_k(w^T tanh(V z_k)); h = sum_k alpha_k W z_k (masked)."""

    def __init__(self, d_in: int, d: int):
        super().__init__()
        self.V, self.w, self.W = nn.Linear(d_in, d), nn.Linear(d, 1, bias=False), nn.Linear(d_in, d)

    def forward(self, z, m):                       # z [..., K, D], m [..., K]
        s = self.w(torch.tanh(self.V(z))).squeeze(-1)
        s = s.masked_fill(m <= 0, -1e9)
        a = torch.softmax(s, -1) * (m.sum(-1, keepdim=True) > 0)
        return (a.unsqueeze(-1) * self.W(z)).sum(-2), a


class UrbanVision(nn.Module):
    def __init__(self, c: UVConfig):
        super().__init__()
        self.c = c
        H = c.hidden
        self.tab = nn.Sequential(nn.Linear(c.d_tab, H), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(H, H))
        d_in = {"level": c.d_img, "change": c.d_img + 1, "both": 2 * c.d_img + 1}[c.img_mode]
        self.pool = AttnPool(d_in, H)
        self.img_post = nn.Sequential(nn.GELU(), nn.Dropout(c.dropout), nn.Linear(H, H))
        self.g_tab, self.g_img = nn.Linear(H + 3, 1), nn.Linear(H + 3, 1)
        self.e_tab, self.e_img = nn.Parameter(torch.zeros(H)), nn.Parameter(torch.zeros(H))
        self.gat = GATv2Conv(H, H // c.heads, heads=c.heads, dropout=c.dropout, add_self_loops=True)
        self.norm = nn.LayerNorm(H)
        self.rnn = nn.GRU(H, H, batch_first=False)
        self.head = nn.Sequential(nn.Linear(H, H), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(H, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)          # starts exactly at persistence

    def _fuse(self, h, r, g_lin, e, avail):
        if self.c.gate:
            g = avail * torch.sigmoid(g_lin(torch.cat([h, r], -1)))
        else:
            g = avail
        return g * h + (1 - g) * e, g

    def forward(self, b: dict, train: bool = False, img_shuffle: torch.Tensor | None = None):
        c = self.c
        T, N = b["y"].shape
        H = c.hidden
        parts, gates = [], {}
        if c.use_tab:
            ht = self.tab(b["tab"])
            ft, gates["tab"] = self._fuse(ht, b["r_tab"], self.g_tab, self.e_tab, b["r_tab"][..., :1])
            parts.append(ft)
        if c.use_img:
            hp = b["has_prev"].unsqueeze(-1).unsqueeze(-1).expand(*b["chip_m"].shape, 1)
            if c.img_mode == "level":
                chips = b["chips"]
            elif c.img_mode == "change":
                chips = torch.cat([b["chips_delta"], hp], -1)
            else:
                chips = torch.cat([b["chips"], b["chips_delta"], hp], -1)
            m = b["chip_m"]
            if img_shuffle is not None:                       # control: permute NTAs within each year
                chips, m = chips[:, img_shuffle], m[:, img_shuffle]
            hi, _ = self.pool(chips, m)
            hi = self.img_post(hi)
            avail = b["r_img"][..., :1] * (m.sum(-1, keepdim=True) > 0)
            if train and c.modality_dropout > 0:
                avail = avail * (torch.rand_like(avail) > c.modality_dropout)
            fi, gates["img"] = self._fuse(hi, b["r_img"], self.g_img, self.e_img, avail)
            parts.append(fi)
        h = torch.stack(parts, 0).sum(0)                       # [T, N, H]
        if c.graph:
            ei = b["edge_index"]
            h = self.norm(h + torch.stack([self.gat(h[t], ei) for t in range(T)], 0))
        if c.gru:
            h, _ = self.rnn(h)                                 # sequence over T, batch N
        delta = self.head(h).squeeze(-1)
        yp = b["y_persist"].clamp(EPS, 1 - EPS)
        yhat = torch.sigmoid(torch.log(yp / (1 - yp)) + delta)
        return yhat, {k: v.squeeze(-1) for k, v in gates.items()}
