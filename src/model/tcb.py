"""Temporal + causal block used by the TCGT-One architecture."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class TCBConfig:
    d_model: int = 128
    heads: int = 4
    ffn_mult: float = 1.5
    dropout: float = 0.1
    num_relations: int = 512
    edge_bias: bool = True


class TemporalEncoder(nn.Module):
    def __init__(self, cfg: TCBConfig) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.heads, dropout=cfg.dropout, batch_first=True, bias=False
        )
        hidden = int(cfg.d_model * cfg.ffn_mult)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, cfg.d_model),
        )
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class RelationalGAT(nn.Module):
    def __init__(self, cfg: TCBConfig) -> None:
        super().__init__()
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.edge_bias = nn.Embedding(cfg.num_relations, 1) if cfg.edge_bias else None
        if self.edge_bias is not None:
            nn.init.zeros_(self.edge_bias.weight)

    def forward(self, node_x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        if node_x.ndim == 2:
            node_x = node_x.unsqueeze(0)
        if edge_index.ndim == 2:
            edge_index = edge_index.unsqueeze(0)
        if edge_type.ndim == 1:
            edge_type = edge_type.unsqueeze(0)

        outputs = []
        for nodes, edges, etype in zip(node_x, edge_index, edge_type):
            if edges.numel() == 0:
                outputs.append(nodes)
                continue
            input_dtype = nodes.dtype
            nodes = nodes.to(self.q_proj.weight.dtype)
            src, dst = edges.long()
            q = self.q_proj(nodes)
            k = self.k_proj(nodes)
            v = self.v_proj(nodes)
            attn_scores = (q[dst] * k[src]).sum(-1) / nodes.size(-1) ** 0.5
            if self.edge_bias is not None:
                bias_idx = etype.long().remainder(self.edge_bias.num_embeddings)
                attn_scores = attn_scores + self.edge_bias(bias_idx).squeeze(-1)
            attn_scores = torch.clamp(attn_scores, max=30.0)
            weights = torch.exp(attn_scores)
            norm = torch.zeros(nodes.size(0), device=nodes.device, dtype=weights.dtype)
            norm.index_add_(0, dst, weights)
            weights = weights / (norm[dst] + 1e-6)
            message = weights.unsqueeze(-1) * v[src]
            agg = torch.zeros_like(nodes)
            agg.index_add_(0, dst, message)
            out = self.out_proj(agg)
            updated = self.norm(nodes + self.dropout(out))
            outputs.append(updated.to(input_dtype))

        stacked = torch.stack(outputs, dim=0)
        return stacked.to(node_x.dtype)


class Gate(nn.Module):
    def __init__(self, cfg: TCBConfig) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, temporal: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.mlp(torch.cat([temporal, causal], dim=-1)))
        fused = gate * temporal + (1.0 - gate) * causal
        return self.norm(fused)


class TCBBlock(nn.Module):
    def __init__(self, cfg: TCBConfig) -> None:
        super().__init__()
        self.temporal = TemporalEncoder(cfg)
        self.causal = RelationalGAT(cfg)
        self.gate = Gate(cfg)

    def forward(
        self,
        seq_x: torch.Tensor,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        temporal_out = self.temporal(seq_x, key_padding_mask=key_padding_mask)
        causal_out = self.causal(node_x, edge_index, edge_type)
        causal_out = causal_out.to(temporal_out.dtype)
        temporal_summary = temporal_out[:, -1, :]
        causal_summary = causal_out.mean(dim=1) if causal_out.ndim == 3 else causal_out
        fused = self.gate(temporal_summary, causal_summary)
        return temporal_out, causal_out, fused