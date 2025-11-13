"""Metrics for anomaly detection evaluation."""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from sklearn import metrics


def compute_metrics(scores: Sequence[float], labels: Sequence[int]) -> Dict[str, float]:
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    auroc = metrics.roc_auc_score(labels, scores)
    precision, recall, _ = metrics.precision_recall_curve(labels, scores)
    pr_auc = metrics.auc(recall, precision)
    fpr, tpr, thresholds = metrics.roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return {
        "auroc": float(auroc),
        "pr_auc": float(pr_auc),
        "eer": float(eer),
    }


def interval_recall(
    predictions: Iterable[Tuple[str, float, float]],
    ground_truth: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    recalls: Dict[str, float] = {}
    for label, (start, end) in ground_truth.items():
        covered = 0.0
        total = end - start
        for _, p_start, p_end in predictions:
            overlap_start = max(start, p_start)
            overlap_end = min(end, p_end)
            if overlap_end > overlap_start:
                covered += overlap_end - overlap_start
        recalls[label] = covered / total if total > 0 else 0.0
    return recalls


def precision_from_intervals(
    predictions: Iterable[Tuple[str, float, float]],
    ground_truth: Dict[str, Tuple[float, float]],
) -> float:
    preds = list(predictions)
    if not preds:
        return 1.0
    positives = 0
    for _, start, end in preds:
        for _, (gt_start, gt_end) in ground_truth.items():
            if end > gt_start and start < gt_end:
                positives += 1
                break
    return positives / len(preds)