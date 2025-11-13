"""Inference utilities for window-level scoring and thresholding."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from ..model.tcgt_one import TCGTOne


@dataclass
class InferenceConfig:
    device: str = "cuda"
    batch_size: int = 64
    merge_top_percent: float = 0.05
    threshold_method: str = "evt"
    alpha: float = 0.02
    calibration_gamma_events: float = 0.1
    calibration_gamma_edges: float = 0.1
    conformal_reference: List[float] | None = None


class InferenceEngine:
    def __init__(self, model: TCGTOne, cfg: InferenceConfig) -> None:
        self.model = model.to(cfg.device)
        self.cfg = cfg

    @torch.no_grad()
    def run(self, dataloader: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, np.ndarray]:
        self.model.eval()
        window_ids: List[Sequence] = []
        scores: List[float] = []
        node_outputs: List[Dict[str, object]] = []
        volumes: List[Tuple[float, float]] = []
        metadata_records: List[Dict[str, object] | None] = []
        for batch in dataloader:
            batch = {k: v.to(self.cfg.device) if torch.is_tensor(v) else v for k, v in batch.items()}
            outputs = self.model(batch)
            raw_scores = outputs["window_score"].detach().cpu().numpy()
            calibrated = self._calibrate_scores(raw_scores, batch)
            events = batch["X_seq"].sum(dim=(1, 2)).detach().cpu().numpy()
            edge_counts = (batch["edge_type"] != 0).sum(dim=1).detach().cpu().numpy()
            node_metadata_batch = batch.get("metadata")
            window_id_batch = batch.get("window_id", [])
            node_scores = outputs.get("node_score")
            node_ids_tensor = batch.get("node_ids")
            node_type_tensor = batch.get("node_type")
            if node_scores is not None:
                node_scores = node_scores.detach().cpu()
            if node_ids_tensor is not None:
                node_ids_tensor = node_ids_tensor.detach().cpu()
            if node_type_tensor is not None:
                node_type_tensor = node_type_tensor.cpu()
            for idx, window_id in enumerate(window_id_batch):
                window_ids.append(window_id)
                scores.append(float(calibrated[idx]))
                volumes.append((float(events[idx]), float(edge_counts[idx])))
                metadata_entry = None
                if node_metadata_batch is not None:
                    metadata_entry = node_metadata_batch[idx]
                metadata_records.append(metadata_entry)
                if node_scores is not None and node_ids_tensor is not None:
                    mask = (
                        node_type_tensor[idx] != -1
                        if node_type_tensor is not None
                        else torch.ones_like(node_ids_tensor[idx], dtype=torch.bool)
                    )
                    ids = node_ids_tensor[idx][mask].numpy()
                    scores_np = node_scores[idx][mask].numpy()
                    record: Dict[str, object] = {
                        "node_ids": ids,
                        "scores": scores_np,
                    }
                    if node_type_tensor is not None:
                        record["node_type"] = node_type_tensor[idx][mask].numpy()
                    if metadata_entry and "nodes" in metadata_entry:
                        node_meta_map = metadata_entry.get("nodes", {})
                        record["metadata"] = {
                            str(int(nid)): node_meta_map.get(int(nid)) for nid in ids
                        }
                    node_outputs.append(record)
        return {
            "window_ids": np.array(window_ids, dtype=object),
            "scores": np.asarray(scores),
            "volumes": np.asarray(volumes),
            "node_scores": node_outputs if node_outputs else None,
            "metadata": metadata_records if any(metadata_records) else None,
        }

    def merge_windows(self, window_ids: np.ndarray, scores: np.ndarray) -> List[tuple]:
        if len(window_ids) == 0:
            return []
        order = np.argsort(scores)[::-1]
        top_k = int(len(order) * self.cfg.merge_top_percent)
        top_k = max(1, top_k)
        selected = order[:top_k]
        merged: List[tuple] = []
        seen = set()
        for idx in selected:
            day, start_ts = window_ids[idx]
            if (day, start_ts) in seen:
                continue
            seen.add((day, start_ts))
            merged.append((day, start_ts, scores[idx]))
        return merged

    def determine_threshold(self, scores: np.ndarray) -> float:
        if scores.size == 0:
            return float("inf")
        method = self.cfg.threshold_method.lower()
        if method == "evt":
            return self._evt_threshold(scores, self.cfg.alpha)
        if method == "conformal" and self.cfg.conformal_reference:
            reference = np.asarray(self.cfg.conformal_reference)
            return float(np.quantile(reference, 1 - self.cfg.alpha))
        return float(np.quantile(scores, 1 - self.cfg.alpha))

    def _evt_threshold(self, scores: np.ndarray, alpha: float) -> float:
        if scores.size < 10:
            return float(np.max(scores))
        tail_count = max(int(scores.size * max(alpha, 0.01)), 1)
        threshold = np.partition(scores, -tail_count)[-tail_count]
        tail = scores[scores >= threshold] - threshold
        if tail.size < 2 or np.var(tail) <= 1e-6:
            return float(threshold)
        mean = np.mean(tail)
        var = np.var(tail)
        xi = max(0.0, 0.5 * (1 - (mean * mean) / var))
        beta = mean * (1 - xi)
        scale = tail_count / max(alpha * scores.size, 1e-6)
        quantile = threshold + (beta / max(xi, 1e-6)) * (scale ** xi - 1)
        return float(quantile)

    def _calibrate_scores(self, raw_scores: np.ndarray, batch: Dict[str, torch.Tensor]) -> np.ndarray:
        if raw_scores.size == 0:
            return raw_scores
        events = batch["X_seq"].sum(dim=(1, 2)).detach().cpu().numpy()
        edges = (batch["edge_type"] != 0).sum(dim=1).detach().cpu().numpy()
        denom = (
            1e-6
            + 1.0
            + self.cfg.calibration_gamma_events * np.log1p(events)
            + self.cfg.calibration_gamma_edges * np.log1p(edges)
        )
        return raw_scores / denom