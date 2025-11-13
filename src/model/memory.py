"""Lightweight per-node memory for temporal buckets."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable
import math

import torch
from torch import nn


@dataclass
class MemoryConfig:
    mem_dim: int = 48
    momentum: float = 0.1
    max_entries: int | None = None
    decay: float = 1.0


class NodeMemory(nn.Module):
    def __init__(self, cfg: MemoryConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("_dummy", torch.zeros(1), persistent=False)
        self._state: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._last_ts: "OrderedDict[int, float]" = OrderedDict()

    @property
    def device(self) -> torch.device:
        return self._dummy.device

    def reset(self) -> None:
        self._state.clear()
        self._last_ts.clear()

    def read(self, node_ids: torch.Tensor, *, return_last_ts: bool = False):
        memories = []
        last_ts: list[float] = []
        for node_id in node_ids.tolist():
            if node_id in self._state:
                value = self._state.pop(node_id)
                ts = self._last_ts.pop(node_id, float("nan"))
                self._state[node_id] = value
                self._last_ts[node_id] = ts
                memories.append(value.to(self.device))
                last_ts.append(ts)
            else:
                memories.append(torch.zeros(self.cfg.mem_dim, device=self.device))
                last_ts.append(float("nan"))
        stacked = torch.stack(memories, dim=0)
        if return_last_ts:
            return stacked, torch.tensor(last_ts, device=self.device)
        return stacked

    def commit(
        self,
        node_ids: torch.Tensor,
        values: torch.Tensor,
        *,
        timestamps: torch.Tensor | None = None,
    ) -> None:
        momentum = self.cfg.momentum
        ts_iter: Iterable[float]
        if timestamps is None:
            ts_iter = (float("nan") for _ in range(values.size(0)))
        else:
            ts_iter = [float(t) for t in timestamps.tolist()]
        for node_id, value, ts in zip(node_ids.tolist(), values, ts_iter):
            value = value.detach().to("cpu")
            if node_id in self._state:
                old = self._state.pop(node_id)
                updated = (1 - momentum) * old + momentum * value
                self._state[node_id] = updated
            else:
                self._state[node_id] = value.clone()
            if not math.isnan(ts):
                self._last_ts[node_id] = ts
            elif node_id in self._last_ts:
                self._last_ts[node_id] = self._last_ts[node_id]
            self._trim()

    def decay_(self, factor: float | None = None) -> None:
        decay = float(factor if factor is not None else self.cfg.decay)
        if decay >= 1.0:
            return
        keys = list(self._state.keys())
        for key in keys:
            self._state[key] = self._state[key] * decay

    def _trim(self) -> None:
        limit = self.cfg.max_entries
        if limit is None or limit <= 0:
            return
        while len(self._state) > limit:
            old_key, _ = self._state.popitem(last=False)
            self._last_ts.pop(old_key, None)