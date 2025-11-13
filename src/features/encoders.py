"""Feature encoding helpers for nodes, edges and temporal buckets."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from .tokenizers import embed_numeric_features, process_text_features

NODE_MODEL_DIM = 128
EDGE_MODEL_DIM = 128
SEQ_MODEL_DIM = 128

_READ_TYPES = {
    "read",
}
_WRITE_TYPES = {
    "write",
    "truncate",
    "open",
}
_EXEC_TYPES = {
    "execute",
}
_NETWORK_TYPES = {
    "sendto",
    "sendmsg",
    "recvfrom",
    "recvmsg",
    "connect",
    "accept",
    "flows_to",
    "bind",
}


def _node_text_dim() -> int:
    sample = process_text_features("/", "ls")
    return int(sample.shape[0])


def _node_numeric_dim() -> int:
    sample = embed_numeric_features({"type": 0, "uid": 0, "gid": 0, "ppid": 0})
    return int(sample.shape[0])


NODE_TEXT_DIM = _node_text_dim()
NODE_NUMERIC_DIM = _node_numeric_dim()
NODE_BEHAV_DIM = 15
_BEHAV_MIN = np.zeros(NODE_BEHAV_DIM, dtype=np.float32)
_BEHAV_MAX = np.array(
    [
        512.0,  # total events cap per node within a window
        5.0,  # distinct action categories (read/write/execute/network/other)
        1.0,  # dominant action ratio
        1.0,  # read ratio
        1.0,  # write ratio
        1.0,  # execute ratio
        1.0,  # network ratio
        1.0,  # other ratio
        1.0,  # outgoing ratio
        1.0,  # incoming ratio
        900.0,  # mean idle duration (seconds)
        900.0,  # max idle duration (seconds)
        900.0,  # min idle duration (seconds)
        900.0,  # cumulative active time (seconds)
        900.0,  # lifespan (seconds)
    ],
    dtype=np.float32,
)
_BEHAV_RANGE = np.maximum(_BEHAV_MAX - _BEHAV_MIN, 1e-6)
NODE_INPUT_DIM = NODE_TEXT_DIM + NODE_NUMERIC_DIM + NODE_BEHAV_DIM

EDGE_INPUT_DIM = 8
SEQ_INPUT_DIM = 6
GRAPH_STAT_DIM = 3


def _normalise_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return float(numerator) / float(denominator)


def _bucketise_action(name: str | None) -> str:
    if not name:
        return "other"
    name = name.lower()
    if name.startswith("event_"):
        name = name[6:]
    if name in _READ_TYPES:
        return "read"
    if name in _WRITE_TYPES:
        return "write"
    if name in _EXEC_TYPES:
        return "execute"
    if name in _NETWORK_TYPES:
        return "network"
    return "other"


def _normalise_behavior(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, _BEHAV_MIN, _BEHAV_MAX)
    scaled = (clipped - _BEHAV_MIN) / _BEHAV_RANGE
    norm = float(np.linalg.norm(scaled))
    if norm > 0.0:
        scaled /= norm
    return scaled


def build_behavior_features(events: Sequence[dict] | None) -> np.ndarray:
    """Compute action frequency and idle statistics for a node."""

    values = np.zeros(NODE_BEHAV_DIM, dtype=np.float32)
    if not events:
        return values

    total = float(len(events))
    etype_names = []
    timestamps: list[float] = []
    direction_counts: Counter[str] = Counter()
    for event in events:
        etype_name = event.get("etype_name")
        if not etype_name:
            etype_name = event.get("etype_raw")
        if not etype_name and event.get("etype") is not None:
            etype_name = str(event.get("etype"))
        etype_names.append(_bucketise_action(etype_name))
        t_val = event.get("t")
        if isinstance(t_val, (int, float)) and np.isfinite(t_val):
            timestamps.append(float(t_val))
        direction = event.get("direction")
        if direction in {"out", "in"}:
            direction_counts[direction] += 1

    counter = Counter(etype_names)
    values[0] = total
    values[1] = float(len(counter))
    values[2] = max((count / total for count in counter.values()), default=0.0)
    values[3] = _normalise_ratio(counter.get("read", 0), total)
    values[4] = _normalise_ratio(counter.get("write", 0), total)
    values[5] = _normalise_ratio(counter.get("execute", 0), total)
    values[6] = _normalise_ratio(counter.get("network", 0), total)
    known_ratio = values[3] + values[4] + values[5] + values[6]
    values[7] = max(0.0, 1.0 - known_ratio)
    values[8] = _normalise_ratio(direction_counts.get("out", 0), total)
    values[9] = _normalise_ratio(direction_counts.get("in", 0), total)

    if len(timestamps) > 1:
        timestamps.sort()
        diffs = np.diff(timestamps)
        if diffs.size:
            idle_threshold = 1.0
            active_mask = diffs < idle_threshold
            idle_mask = ~active_mask
            idle_diffs = diffs[idle_mask]
            if idle_diffs.size:
                values[10] = float(np.mean(idle_diffs))
                values[11] = float(np.max(idle_diffs))
                values[12] = float(np.min(idle_diffs))
            active_sum = float(np.sum(diffs[active_mask])) if np.any(active_mask) else 0.0
            values[13] = active_sum
            values[14] = float(timestamps[-1] - timestamps[0])
    return _normalise_behavior(values)


def build_node_features(row, behavior: np.ndarray | None = None) -> np.ndarray:
    """Return concatenated text + numeric + behavioural node attributes."""

    text_features = process_text_features(row.get("path"), row.get("cmdline"))
    numeric_features = embed_numeric_features(row)
    if behavior is None:
        behavior = np.zeros(NODE_BEHAV_DIM, dtype=np.float32)
    return (
        np.concatenate([text_features, numeric_features, behavior], axis=0)
        .astype(np.float32)
    )


def build_edge_features(edge_rec) -> np.ndarray:
    """Construct lightweight numeric edge descriptors."""

    values = np.zeros(EDGE_INPUT_DIM, dtype=np.float32)
    values[0] = float(edge_rec.get("etype", 0))
    values[1] = float(edge_rec.get("bytes", 0) or 0)
    values[2] = float(edge_rec.get("rt_delay", 0) or 0)
    values[3] = float(edge_rec.get("t", 0) or 0)
    values[4] = float(edge_rec.get("count", 0) or 0)
    values[5] = float(edge_rec.get("burst", 0) or 0)
    values[6] = float(edge_rec.get("score", 0) or 0)
    values[7] = float(edge_rec.get("rare_flag", 0) or 0)
    return values


def bucket_statistics(events: Iterable[dict], *, drop_ratio: float = 0.0, rare_kept: float = 0.0) -> np.ndarray:
    """Compute temporal bucket statistics prior to trainable projection."""

    events = list(events)
    stats = np.zeros(SEQ_INPUT_DIM, dtype=np.float32)
    if not events:
        stats[4] = drop_ratio
        stats[5] = rare_kept
        return stats
    timestamps = [float(e.get("t", 0.0)) for e in events]
    stats[0] = len(events)
    stats[1] = min(timestamps)
    stats[2] = max(timestamps)
    stats[3] = float(sum(e.get("bytes", 0) or 0 for e in events))
    stats[4] = drop_ratio
    stats[5] = rare_kept
    return stats


class TrainableTextProj(nn.Module):
    """Lightweight text projector with selectable mixing strategy."""

    def __init__(
        self,
        in_dim: int = NODE_TEXT_DIM,
        out_dim: int = NODE_MODEL_DIM,
        *,
        mode: str = "mlp",
        chunk_size: int = 16,
        nhead: int | None = None,
    ) -> None:
        super().__init__()
        if in_dim % chunk_size != 0:
            raise ValueError(f"chunk_size={chunk_size} must divide in_dim={in_dim}")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mode = mode
        self.chunk_size = chunk_size
        self.num_chunks = in_dim // chunk_size
        self.norm = nn.LayerNorm(in_dim)
        if mode == "mlp":
            self.body = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
        elif mode == "cnn":
            self.chunk_proj = nn.Linear(chunk_size, out_dim)
            self.conv = nn.Sequential(
                nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.out_linear = nn.Linear(out_dim, out_dim)
        elif mode == "transformer":
            self.chunk_proj = nn.Linear(chunk_size, out_dim)
            if nhead is None:
                candidate = max(1, min(4, out_dim // 32 if out_dim >= 32 else 1))
            else:
                candidate = max(1, nhead)
            while out_dim % candidate != 0 and candidate > 1:
                candidate -= 1
            self.nhead = candidate
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=out_dim,
                nhead=self.nhead,
                dim_feedforward=int(out_dim * 1.5),
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.out_linear = nn.Linear(out_dim, out_dim)
        else:
            raise ValueError(f"Unknown text projection mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        x_norm = self.norm(x_flat)
        if self.mode == "mlp":
            out = self.body(x_norm)
        else:
            x_chunks = x_norm.view(-1, self.num_chunks, self.chunk_size)
            if self.mode == "cnn":
                x_proj = self.chunk_proj(x_chunks)
                x_proj = x_proj.transpose(1, 2)  # (B, C=out_dim, L=num_chunks)
                conv_out = self.conv(x_proj)
                pooled = self.pool(conv_out).squeeze(-1)
                out = self.out_linear(pooled)
            elif self.mode == "transformer":
                x_proj = self.chunk_proj(x_chunks)
                encoded = self.encoder(x_proj)
                pooled = encoded.mean(dim=1)
                out = self.out_linear(pooled)
            else:
                raise RuntimeError("Invalid mode encountered during forward")
        return out.view(*orig_shape, self.out_dim)


class NodeFeatureEncoder(nn.Module):
    """Encode concatenated node features into the model dimension."""

    def __init__(
        self,
        out_dim: int = NODE_MODEL_DIM,
        *,
        use_trainable_text: bool = True,
        text_mode: str = "mlp",
        text_chunk_size: int = 16,
        text_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.use_trainable_text = use_trainable_text
        if use_trainable_text:
            self.text_proj = TrainableTextProj(
                NODE_TEXT_DIM,
                out_dim,
                mode=text_mode,
                chunk_size=text_chunk_size,
                nhead=text_heads,
            )
        else:
            self.text_proj = nn.Sequential(
                nn.LayerNorm(NODE_TEXT_DIM),
                nn.Linear(NODE_TEXT_DIM, out_dim),
            )
        self.numeric_proj = nn.Sequential(
            nn.LayerNorm(NODE_NUMERIC_DIM),
            nn.Linear(NODE_NUMERIC_DIM, out_dim),
        )
        self.behavior_proj = nn.Sequential(
            nn.LayerNorm(NODE_BEHAV_DIM),
            nn.Linear(NODE_BEHAV_DIM, out_dim),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(out_dim * 3),
            nn.Linear(out_dim * 3, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        text = x[..., :NODE_TEXT_DIM]
        numeric = x[
            ..., NODE_TEXT_DIM : NODE_TEXT_DIM + NODE_NUMERIC_DIM
        ]
        behavior = x[..., NODE_TEXT_DIM + NODE_NUMERIC_DIM :]
        text_repr = self.text_proj(text)
        numeric_repr = self.numeric_proj(numeric)
        behavior_repr = self.behavior_proj(behavior)
        fused = torch.cat([text_repr, numeric_repr, behavior_repr], dim=-1)
        return self.fuse(fused)


class EdgeFeatureEncoder(nn.Module):
    def __init__(self, out_dim: int = EDGE_MODEL_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(EDGE_INPUT_DIM),
            nn.Linear(EDGE_INPUT_DIM, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SequenceFeatureEncoder(nn.Module):
    def __init__(self, out_dim: int = SEQ_MODEL_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(SEQ_INPUT_DIM),
            nn.Linear(SEQ_INPUT_DIM, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphStatProjector(nn.Module):
    def __init__(self, out_dim: int = NODE_MODEL_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(GRAPH_STAT_DIM),
            nn.Linear(GRAPH_STAT_DIM, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)