"""DeepSVDD heads for window-level and node-level scoring."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class HeadConfig:
    d_model: int = 128
    hidden_dim: int = 64
    ema: float = 0.99
    soft_boundary: bool = False
    nu: float = 0.1


class DeepSVDDHead(nn.Module):
    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.register_buffer("center", torch.zeros(cfg.hidden_dim))
        self.register_buffer("initialized", torch.tensor(False))
        if cfg.soft_boundary:
            self.log_radius = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("log_radius", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.backbone(x)
        score = torch.sum((embedding - self.center) ** 2, dim=-1)
        if self.cfg.soft_boundary:
            radius = F.softplus(self.log_radius).to(score.dtype)
            shape = (1,) * score.dim()
            radius = radius.view(shape).expand_as(score)
        else:
            radius = torch.zeros_like(score)
        return score, embedding, radius

    @torch.no_grad()
    def update_center(self, embedding: torch.Tensor) -> None:
        embedding = embedding.mean(dim=0)
        if not bool(self.initialized):
            self.center.copy_(embedding)
            self.initialized.fill_(True)
        else:
            self.center.mul_(self.cfg.ema).add_(embedding * (1 - self.cfg.ema))


class TCGTHead(nn.Module):
    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        self.window_head = DeepSVDDHead(cfg)
        self.node_head = DeepSVDDHead(cfg)

    def forward(self, window_repr: torch.Tensor, node_repr: torch.Tensor | None = None) -> dict:
        window_score, window_embedding, window_radius = self.window_head(window_repr)
        outputs = {
            "window_score": window_score,
            "window_embedding": window_embedding,
            "window_radius": window_radius,
        }
        if node_repr is not None:
            flat = node_repr.reshape(-1, node_repr.size(-1))
            node_score, node_embedding, node_radius = self.node_head(flat)
            node_score = node_score.view(node_repr.size(0), node_repr.size(1))
            node_embedding = node_embedding.view(node_repr.size(0), node_repr.size(1), -1)
            outputs.update({
                "node_score": node_score,
                "node_embedding": node_embedding,
                "node_radius": node_radius.view(node_repr.size(0), node_repr.size(1)),
            })
        return outputs

    @torch.no_grad()
    def update_centers(
        self,
        window_embedding: torch.Tensor,
        node_embedding: torch.Tensor | None = None,
    ) -> None:
        self.window_head.update_center(window_embedding)
        if node_embedding is not None:
            flat = node_embedding.reshape(-1, node_embedding.size(-1))
            self.node_head.update_center(flat)

    @torch.no_grad()
    def decay_centers(self, beta: float) -> None:
        if beta <= 0:
            return
        self.window_head.center.mul_(1 - beta)
        self.node_head.center.mul_(1 - beta)