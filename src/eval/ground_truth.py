"""Utilities for handling ground truth intervals and labels."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

WindowId = Tuple[str, float]
IntervalMap = Dict[str, Tuple[float, float]]


def _parse_timestamp(value: object) -> float:
    """Convert a variety of timestamp inputs to seconds since epoch."""

    if isinstance(value, (int, float)):
        return float(value)

    if value is None:
        raise ValueError("Timestamp value is None")

    text = str(value).strip()
    if not text:
        raise ValueError("Empty timestamp string")

    # Try ISO-8601 first (allows both space and 'T').
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(text, fmt)
            dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue

    raise ValueError(f"Unrecognised timestamp format: {value!r}")


def parse_timestamp(value: object) -> float:
    """Public wrapper that normalises timestamps to epoch seconds."""

    return _parse_timestamp(value)


def load_intervals(mapping: Mapping[str, object]) -> IntervalMap:
    """Normalise a ground-truth mapping to epoch-second tuples."""

    intervals: IntervalMap = {}
    for key, value in mapping.items():
        if isinstance(value, Mapping):
            start = value.get("start") or value.get("begin")
            end = value.get("end") or value.get("stop")
        elif isinstance(value, Sequence) and len(value) >= 2:
            start, end = value[0], value[1]
        else:
            raise ValueError(f"Interval for {key!r} must be a mapping or sequence")

        start_ts = _parse_timestamp(start)
        end_ts = _parse_timestamp(end)
        if end_ts < start_ts:
            start_ts, end_ts = end_ts, start_ts
        intervals[key] = (start_ts, end_ts)
    return intervals


def labels_from_intervals(
    window_ids: Iterable[WindowId],
    intervals: IntervalMap,
    window_seconds: float,
    *,
    min_overlap: float = 0.0,
) -> Tuple[MutableMapping[str, int], List[int]]:
    """Generate window-level anomaly labels from ground-truth intervals."""

    label_map: MutableMapping[str, int] = {}
    labels: List[int] = []
    for window_id in window_ids:
        day, start = window_id
        start_ts = float(start)
        end_ts = start_ts + window_seconds
        label = 0
        for _, (gt_start, gt_end) in intervals.items():
            overlap_start = max(start_ts, gt_start)
            overlap_end = min(end_ts, gt_end)
            if overlap_end <= overlap_start:
                continue
            if (overlap_end - overlap_start) >= min_overlap:
                label = 1
                break
        label_map[str((day, start_ts))] = label
        labels.append(label)
    return label_map, labels