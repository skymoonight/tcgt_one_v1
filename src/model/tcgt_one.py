"""TCGT-One model assembly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from ..features.encoders import (
    NODE_TEXT_DIM,
    SEQ_INPUT_DIM,
    GraphStatProjector,
    NodeFeatureEncoder,
    SequenceFeatureEncoder,
)
from .head import HeadConfig, TCGTHead
from .memory import MemoryConfig, NodeMemory
from .tcb import TCBBlock, TCBConfig


@dataclass
class ModelConfig:
    d_model: int = 128
    layers: int = 3
    heads: int = 4
    ffn_mult: float = 1.5
    dropout: float = 0.1
    num_relations: int = 512
    edge_bias: bool = True
    mem_dim: int = 48
    memory_max_nodes: int | None = 200_000
    memory_decay: float = 0.98
    node_aux: bool = True
    use_trainable_text_proj: bool = True
    text_proj_type: str = "transformer"
    text_proj_chunk: int = 16
    text_proj_heads: int | None = None
    pretext: bool = False
    soft_boundary: bool = False
    nu: float = 0.1


class TCGTOne(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        tcb_cfg = TCBConfig(
            d_model=cfg.d_model,
            heads=cfg.heads,
            ffn_mult=cfg.ffn_mult,
            dropout=cfg.dropout,
            num_relations=cfg.num_relations,
            edge_bias=cfg.edge_bias,
        )
        self.blocks = nn.ModuleList([TCBBlock(tcb_cfg) for _ in range(cfg.layers)])
        self.head = TCGTHead(HeadConfig(d_model=cfg.d_model, soft_boundary=cfg.soft_boundary, nu=cfg.nu))
        self.memory = (
            NodeMemory(
                MemoryConfig(
                    mem_dim=cfg.mem_dim,
                    max_entries=cfg.memory_max_nodes,
                    decay=cfg.memory_decay,
                )
            )
            if cfg.mem_dim > 0
            else None
        )
        self.memory_in = nn.Linear(cfg.mem_dim, cfg.d_model) if cfg.mem_dim > 0 else None
        self.memory_out = nn.Linear(cfg.d_model, cfg.mem_dim) if cfg.mem_dim > 0 else None
        self.node_encoder = NodeFeatureEncoder(
            cfg.d_model,
            use_trainable_text=cfg.use_trainable_text_proj,
            text_mode=cfg.text_proj_type,
            text_chunk_size=cfg.text_proj_chunk,
            text_heads=cfg.text_proj_heads,
        )
        self.seq_encoder = SequenceFeatureEncoder(cfg.d_model)
        self.graph_proj = GraphStatProjector(cfg.d_model)
        self.graph_sketch_proj: nn.Linear | None = None
        self.pretext_enable = cfg.pretext
        if self.pretext_enable:
            self.mtr_head = nn.Linear(cfg.d_model, NODE_TEXT_DIM)
            self.nbp_head = nn.Linear(cfg.d_model, SEQ_INPUT_DIM)
        else:
            self.mtr_head = None
            self.nbp_head = None
        self.cfg = cfg

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq_base = batch["X_seq"].float()
        node_base = batch["node_x"].float()
        edge_index = batch["edge_index"].long()
        edge_type = batch["edge_type"].long()
        key_padding_mask = batch.get("key_padding_mask")
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.bool()
        node_ids = batch.get("node_ids")
        node_last_t = batch.get("node_last_t")
        node_types = batch.get("node_type")

        if self.pretext_enable and self.training:
            text_part = node_base[..., :NODE_TEXT_DIM]
            mask = torch.rand_like(text_part).lt(0.15)
            node_input = node_base.clone()
            node_input[..., :NODE_TEXT_DIM][mask] = 0.0
            mtr_mask = mask
        else:
            node_input = node_base
            mtr_mask = torch.zeros_like(node_base[..., :NODE_TEXT_DIM], dtype=torch.bool)

        node_x = self.node_encoder(node_input)
        seq_x = self.seq_encoder(seq_base)

        graph_stats = batch.get("graph_stats")
        if graph_stats is not None:
            seq_x[:, -1, :] = seq_x[:, -1, :] + self.graph_proj(graph_stats.float())

        if self.memory is not None and node_ids is not None:
            mem_features = []
            for ids in node_ids:
                mem = self.memory.read(ids.to(dtype=torch.long, device="cpu"))
                mem_features.append(mem.to(seq_x.device))
            memory_tensor = torch.stack(mem_features, dim=0)
            node_x = node_x + self.memory_in(memory_tensor)

        fused = None
        for block in self.blocks:
            temporal_out, causal_out, fused = block(
                seq_x,
                node_x,
                edge_index,
                edge_type,
                key_padding_mask=key_padding_mask,
            )
            seq_x = temporal_out
            node_x = causal_out

        assert fused is not None
        graph_sketch = batch.get("graph_sketch")
        if graph_sketch is not None:
            if self.graph_sketch_proj is None:
                self.graph_sketch_proj = nn.Linear(graph_sketch.size(-1), self.cfg.d_model).to(fused.device)
            fused = fused + self.graph_sketch_proj(graph_sketch.float())

        node_repr = node_x if self.cfg.node_aux else None
        outputs = self.head(fused, node_repr)
        outputs.update({
            "temporal": seq_x,
            "causal": node_x,
            "fused": fused,
            "node_ids": node_ids,
        })

        if self.pretext_enable:
            if self.mtr_head is not None:
                outputs["mtr_pred"] = self.mtr_head(node_x)
                outputs["mtr_target"] = node_base[..., :NODE_TEXT_DIM]
                outputs["mtr_mask"] = mtr_mask
            if self.nbp_head is not None:
                nbp_pred = self.nbp_head(seq_x[:, :-1, :])
                outputs["nbp_pred"] = nbp_pred
                outputs["nbp_target"] = seq_base[:, 1:, :SEQ_INPUT_DIM]
                if key_padding_mask is not None:
                    outputs["nbp_mask"] = (~key_padding_mask[:, 1:]).float()
                else:
                    outputs["nbp_mask"] = torch.ones_like(seq_base[:, 1:, 0])

        if self.memory is not None and node_ids is not None:
            with torch.no_grad():
                for idx, (ids, node_state) in enumerate(zip(node_ids, node_x)):
                    compressed = self.memory_out(node_state)
                    if node_types is not None:
                        type_row = node_types[idx]
                        valid_mask = type_row >= 0
                    else:
                        valid_mask = torch.ones_like(ids, dtype=torch.bool)
                    ids_valid = ids[valid_mask]
                    comp_valid = compressed[valid_mask]
                    if ids_valid.numel() == 0:
                        continue
                    if node_last_t is not None:
                        ts_row = node_last_t[idx]
                        ts_valid = ts_row[valid_mask].detach().cpu()
                    else:
                        ts_valid = None
                    self.memory.commit(
                        ids_valid.to(dtype=torch.long),
                        comp_valid,
                        timestamps=ts_valid,
                    )

        return outputs