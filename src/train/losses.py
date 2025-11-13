"""Loss components for TCGT-One training."""
from __future__ import annotations

from typing import Dict

import torch


def deep_svdd_loss(
    scores: torch.Tensor,
    radius: torch.Tensor | None = None,
    *,
    soft_boundary: bool = False,
    nu: float = 0.1,
) -> torch.Tensor:
    if not soft_boundary or radius is None:
        return scores.mean()
    radius_sq = radius.pow(2)
    slack = torch.relu(scores - radius_sq)
    return radius_sq.mean() + (1.0 / max(nu, 1e-6)) * slack.mean()


def temporal_consistency_loss(temporal_embeddings: torch.Tensor) -> torch.Tensor:
    if temporal_embeddings.size(1) < 2:
        return torch.zeros(1, device=temporal_embeddings.device)
    diffs = temporal_embeddings[:, 1:, :] - temporal_embeddings[:, :-1, :]
    return diffs.pow(2).mean()


def causal_smoothness_loss(node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.zeros(1, device=node_embeddings.device)
    if node_embeddings.ndim == 3:
        node_embeddings = node_embeddings.reshape(-1, node_embeddings.size(-1))
    if edge_index.ndim == 3:
        edge_index = edge_index.reshape(2, -1)
    src, dst = edge_index.long()
    diffs = node_embeddings[src] - node_embeddings[dst]
    return diffs.pow(2).mean()


def node_aux_loss(node_scores: torch.Tensor) -> torch.Tensor:
    return node_scores.mean()


def compute_total_loss(
    outputs: Dict[str, torch.Tensor],
    edge_index: torch.Tensor,
    weights: Dict[str, float],
    *,
    soft_boundary: bool = False,
    nu: float = 0.1,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    losses: Dict[str, torch.Tensor] = {}
    radius = outputs.get("window_radius")
    losses["main"] = deep_svdd_loss(outputs["window_score"], radius, soft_boundary=soft_boundary, nu=nu)
    losses["temp_consistency"] = temporal_consistency_loss(outputs["temporal"])
    losses["causal_smoothness"] = causal_smoothness_loss(outputs["causal"], edge_index)
    node_score = outputs.get("node_score")
    losses["node_aux"] = node_aux_loss(node_score) if node_score is not None else torch.zeros_like(losses["main"])
    if "mtr_pred" in outputs:
        losses["mtr"] = masked_reconstruction_loss(
            outputs["mtr_pred"], outputs["mtr_target"], outputs["mtr_mask"]
        )
    if "nbp_pred" in outputs:
        losses["nbp"] = next_bucket_prediction_loss(
            outputs["nbp_pred"], outputs["nbp_target"], outputs.get("nbp_mask")
        )

    total = torch.zeros_like(losses["main"])
    for key, value in losses.items():
        weight = weights.get(key, 0.0)
        total = total + weight * value
    total = total + losses["main"]  # always include the main term
    return total, losses


def masked_reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if mask is None:
        return torch.zeros(1, device=pred.device)
    mask = mask.float()
    denom = mask.sum().clamp_min(1.0)
    return ((pred - target) ** 2 * mask).sum() / denom


def next_bucket_prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones_like(target[..., 0])
    denom = mask.sum().clamp_min(1.0)
    error = (pred - target) ** 2
    return (error.sum(dim=-1) * mask).sum() / denom