"""Window and subgraph construction utilities.

The :class:`WindowBuilder` slices per-day provenance graphs into fixed-duration
windows with overlapping strides, applies temporal bucketing and constructs
local subgraphs that can be consumed by the TCGT-One model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Tuple

import numpy as np
import pandas as pd

from ..features.encoders import (
    SEQ_INPUT_DIM,
    bucket_statistics,
    build_behavior_features,
    build_edge_features,
    build_node_features,
)


def _to_python(value):
    """Convert pandas/numpy scalars to plain Python types."""

    if value is None:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (np.generic,)):
        return value.item()
    if pd.isna(value):
        return None
    return value


@dataclass
class WindowBuilder:
    window_min: int = 15
    stride_min: int = 5
    time_bucket_sec: int = 5
    k_hop: int = 2
    max_edges_per_type: int = 8
    max_buckets: int | None = None
    max_nodes: int | None = None
    rare_sampling: bool = True
    lambda_ifreq: float = 0.6
    lambda_pmi: float = 0.3
    lambda_burst: float = 0.1
    min_quota_per_type: int = 1
    sketch_dim: int = 0
    include_metadata: bool = False
    bucket_event_limit: int = 16
    bucket_summary_topk: int = 3

    def _prepare_global_stats(self, edges_df: pd.DataFrame) -> None:
        if "bytes" not in edges_df.columns:
            edges_df["bytes"] = 0.0
        else:
            edges_df["bytes"] = edges_df["bytes"].fillna(0.0)
        self._etype_freq = edges_df["etype"].value_counts().to_dict()
        pair_counts = edges_df.groupby(["src", "dst", "etype"]).size()
        self._pair_freq = pair_counts.to_dict()
        bytes_sum = edges_df.groupby("etype")["bytes"].sum(min_count=1)
        counts = edges_df.groupby("etype").size()
        self._etype_avg_bytes = {
            int(etype): float(bytes_sum.get(etype, 0.0)) / max(float(counts.get(etype, 0.0)), 1.0)
            for etype in self._etype_freq
        }
        inv_freqs = [1.0 / (freq + 1.0) for freq in self._etype_freq.values()]
        self._rare_threshold = float(np.median(inv_freqs)) if inv_freqs else 0.0
        # Defer sketch projection initialisation until node feature dimensionality is
        # known.  Recent refactors allow behavioural/metadata features to grow, so we
        # regenerate the projection matrix lazily once we observe a concrete sample.
        self._sketch_matrix = None

    def iterate_window_starts(self, edges_df: pd.DataFrame) -> Iterator[float]:
        """Yield window start timestamps that contain at least one edge."""

        if edges_df.empty:
            return iter(())

        edges_df = edges_df.sort_values("t").reset_index(drop=True)
        start_ts = float(edges_df["t"].min())
        end_ts = float(edges_df["t"].max())

        window_span = self.window_min * 60
        stride_span = self.stride_min * 60
        if stride_span <= 0:
            raise ValueError("stride_min must be positive")

        t_values = edges_df["t"].to_numpy(dtype=np.float64)
        window_starts = np.arange(start_ts, end_ts + 1e-6, stride_span)
        for window_start in window_starts:
            window_end = window_start + window_span
            mask = (t_values >= window_start) & (t_values < window_end)
            if np.any(mask):
                yield float(window_start)

    def build(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> Iterator[Dict]:
        """Yield windowed samples with temporal buckets and subgraphs."""

        if edges_df.empty:
            return iter(())

        edges_df = edges_df.sort_values("t").reset_index(drop=True)
        self._prepare_global_stats(edges_df)
        start_ts = float(edges_df["t"].min())
        end_ts = float(edges_df["t"].max())

        window_span = self.window_min * 60
        stride_span = self.stride_min * 60
        bucket_span = self.time_bucket_sec
        if bucket_span <= 0:
            raise ValueError("time_bucket_sec must be positive")
        buckets_per_window = int(np.ceil(window_span / bucket_span))
        if self.max_buckets is not None:
            buckets_per_window = int(min(self.max_buckets, buckets_per_window))
            if buckets_per_window <= 0:
                buckets_per_window = 1

        node_indexed = nodes_df.set_index("node_id", drop=False)

        t_values = edges_df["t"].to_numpy(dtype=np.float64)

        window_starts = np.arange(start_ts, end_ts + 1e-6, stride_span)
        for window_start in window_starts:
            window_end = window_start + window_span
            mask = (t_values >= window_start) & (t_values < window_end)
            if not np.any(mask):
                continue

            window_edges = edges_df.loc[mask].copy()
            window_edges["bucket_idx"] = ((window_edges["t"] - window_start) // bucket_span).astype(int)
            window_edges = window_edges[window_edges["bucket_idx"] < buckets_per_window]
            if window_edges.empty:
                continue

            local_nodes = sorted(self._collect_k_hop_nodes(window_edges, edges_df, depth=self.k_hop))

            node_event_map: Dict[int, List[dict]] = {}
            edge_records = window_edges.to_dict("records")
            for rec in edge_records:
                t_val = rec.get("t")
                event_t = float(t_val) if t_val is not None else None
                base_event = {
                    "etype": rec.get("etype"),
                    "etype_name": rec.get("etype_name"),
                    "etype_raw": rec.get("etype_raw"),
                    "t": event_t,
                }
                for role, direction in (("src", "out"), ("dst", "in")):
                    nid_val = rec.get(role)
                    if nid_val is None:
                        continue
                    try:
                        nid_int = int(nid_val)
                    except (TypeError, ValueError):
                        continue
                    event = dict(base_event)
                    event["direction"] = direction
                    node_event_map.setdefault(nid_int, []).append(event)

            node_features: List[np.ndarray] = []
            node_types: List[int] = []
            valid_node_ids: List[int] = []
            node_last_ts: List[float] = []
            node_metadata: Dict[int, Dict[str, object]] = {}
            for nid in local_nodes:
                if nid not in node_indexed.index:
                    continue
                row = node_indexed.loc[nid]
                events = node_event_map.get(int(nid))
                behavior = build_behavior_features(events)
                if events:
                    ts_vals = [
                        float(ev.get("t"))
                        for ev in events
                        if isinstance(ev.get("t"), (int, float)) and np.isfinite(ev.get("t"))
                    ]
                    last_ts = max(ts_vals) if ts_vals else window_start
                else:
                    last_ts = window_start
                node_features.append(build_node_features(row, behavior))
                node_types.append(int(row.get("type", -1)))
                valid_node_ids.append(int(nid))
                node_last_ts.append(float(last_ts))
                if self.include_metadata:
                    meta: Dict[str, object] = {}
                    for field in (
                        "type",
                        "exe_path",
                        "cmdline",
                        "path",
                        "ext",
                        "uid",
                        "gid",
                        "ppid",
                        "ip",
                        "port",
                        "proto",
                    ):
                        value = row.get(field)
                        value = _to_python(value)
                        if value is None or value == "":
                            continue
                        meta[field] = value
                    node_metadata[int(nid)] = meta
            if not node_features:
                continue

            node_features_arr = np.stack(node_features).astype(np.float32)
            node_types_arr = np.array(node_types, dtype=np.int64)
            node_ids = np.array(valid_node_ids, dtype=np.int64)
            node_last_arr = np.array(node_last_ts, dtype=np.float32)

            if self.max_nodes is not None and node_features_arr.shape[0] > self.max_nodes:
                scores = np.array(
                    [len(node_event_map.get(int(nid), ())) for nid in node_ids],
                    dtype=np.int64,
                )
                keep_order = np.argsort(scores)[::-1][: self.max_nodes]
                keep_order.sort()
                node_features_arr = node_features_arr[keep_order]
                node_types_arr = node_types_arr[keep_order]
                node_ids = node_ids[keep_order]
                node_last_arr = node_last_arr[keep_order]
                if self.include_metadata:
                    filtered_meta: Dict[int, Dict[str, object]] = {}
                    for idx in keep_order:
                        nid = int(valid_node_ids[idx])
                        meta = node_metadata.get(nid)
                        if meta:
                            filtered_meta[nid] = meta
                    node_metadata = filtered_meta

            local_id_map = {nid: idx for idx, nid in enumerate(node_ids)}
            filtered_edges, drop_ratio, rare_kept = self._select_edges(edge_records)

            if not filtered_edges:
                continue

            valid_edges: List[Dict] = []
            edge_features: List[np.ndarray] = []
            for rec in filtered_edges:
                src = local_id_map.get(rec["src"])  # type: ignore[index]
                dst = local_id_map.get(rec["dst"])  # type: ignore[index]
                if src is None or dst is None:
                    continue
                valid_edges.append({"src": src, "dst": dst, "etype": rec.get("etype", -1)})
                edge_features.append(build_edge_features(rec))

            if not valid_edges:
                continue

            edge_index = np.zeros((2, len(valid_edges)), dtype=np.int64)
            edge_type = np.zeros((len(valid_edges),), dtype=np.int64)
            for idx, rec in enumerate(valid_edges):
                edge_index[:, idx] = (rec["src"], rec["dst"])
                edge_type[idx] = int(rec["etype"])

            key_padding_mask = np.ones((buckets_per_window,), dtype=bool)
            seq_features = np.zeros((buckets_per_window, SEQ_INPUT_DIM), dtype=np.float32)
            bucket_context: Dict[int, Dict[str, object]] = {}
            for bucket_idx, group in window_edges.groupby("bucket_idx"):
                if bucket_idx >= buckets_per_window:
                    continue
                seq_features[bucket_idx] = bucket_statistics(
                    group.to_dict("records"), drop_ratio=drop_ratio, rare_kept=rare_kept
                )
                key_padding_mask[bucket_idx] = False
                if self.include_metadata:
                    top_types = (
                        group["etype"].value_counts().head(self.bucket_summary_topk).to_dict()
                        if "etype" in group
                        else {}
                    )
                    events: List[Dict[str, object]] = []
                    limited = (
                        group.sort_values("t").head(self.bucket_event_limit)
                        if "t" in group
                        else group.head(self.bucket_event_limit)
                    )
                    for rec in limited.to_dict("records"):
                        events.append(
                            {
                                "src": int(rec.get("src", -1)),
                                "dst": int(rec.get("dst", -1)),
                                "etype": int(rec.get("etype", -1)),
                                "t": float(rec.get("t", 0.0)) if rec.get("t") is not None else None,
                                "bytes": _to_python(rec.get("bytes")),
                            }
                        )
                    bucket_context[int(bucket_idx)] = {
                        "top_types": {
                            (str(int(k)) if isinstance(k, (int, np.integer)) else str(k)): int(v)
                            for k, v in top_types.items()
                        },
                        "events": events,
                    }

            graph_stats = np.array(
                [
                    drop_ratio,
                    rare_kept,
                    float(len(filtered_edges)) / max(len(edge_records), 1.0),
                ],
                dtype=np.float32,
            )

            sketch = None
            if self.sketch_dim and len(valid_edges) > 0:
                feature_dim = int(node_features_arr.shape[1])
                if (
                    self._sketch_matrix is None
                    or self._sketch_matrix.shape[0] != self.sketch_dim
                    or self._sketch_matrix.shape[1] != feature_dim
                ):
                    rng = np.random.default_rng(123)
                    self._sketch_matrix = rng.standard_normal(
                        (self.sketch_dim, feature_dim), dtype=np.float32
                    )
                features = np.zeros((len(valid_edges), feature_dim), dtype=np.float32)
                for idx, rec in enumerate(valid_edges):
                    src = rec["src"]
                    dst = rec["dst"]
                    if src >= 0:
                        features[idx, src % feature_dim] += 1.0
                    if dst >= 0:
                        features[idx, dst % feature_dim] += 1.0
                sketch = (features @ self._sketch_matrix.T).mean(axis=0)

            sample = {
                "window_id": (int(window_edges.iloc[0].get("day", 0)), window_start),
                "X_seq": seq_features,
                "node_x": node_features_arr,
                "edge_index": edge_index,
                "edge_type": edge_type,
                "node_type": node_types_arr,
                "node_ids": node_ids,
                "node_last_t": node_last_arr,
                "key_padding_mask": key_padding_mask,
                "edge_attr": np.stack(edge_features).astype(np.float32) if edge_features else None,
                "graph_stats": graph_stats,
                "graph_sketch": sketch.astype(np.float32) if sketch is not None else None,
            }
            if self.include_metadata:
                sample["metadata"] = {
                    "nodes": node_metadata,
                    "bucket_events": [
                        {"bucket": idx, **bucket_context[idx]}
                        for idx in sorted(bucket_context.keys())
                    ],
                }
            yield sample

    def _collect_k_hop_nodes(
        self,
        window_edges: pd.DataFrame,
        full_edges: pd.DataFrame,
        depth: int,
    ) -> Iterable[int]:
        seeds = set(window_edges["src"]).union(window_edges["dst"])
        if depth <= 1:
            return seeds

        adjacency: Dict[int, List[int]] = {}
        for src, dst in zip(full_edges["src"], full_edges["dst"]):
            adjacency.setdefault(int(src), []).append(int(dst))
            adjacency.setdefault(int(dst), []).append(int(src))

        frontier = set(seeds)
        visited = set(seeds)
        for _ in range(depth - 1):
            next_frontier: set[int] = set()
            for node in frontier:
                for nbr in adjacency.get(int(node), ()):  # type: ignore[arg-type]
                    if nbr not in visited:
                        visited.add(nbr)
                        next_frontier.add(nbr)
            frontier = next_frontier
            if not frontier:
                break
        return visited

    def _edge_score(self, rec: Dict) -> Tuple[float, float, float]:
        etype = int(rec.get("etype", -1))
        freq = float(self._etype_freq.get(etype, 0.0))
        inv_freq = 1.0 / (freq + 1.0)
        pair_freq = float(self._pair_freq.get((rec.get("src"), rec.get("dst"), etype), 0.0))
        inv_pair = 1.0 / (pair_freq + 1.0)
        avg_bytes = self._etype_avg_bytes.get(etype, 1.0)
        burst = float(rec.get("bytes", 0) or 0) / (avg_bytes + 1e-6)
        score = self.lambda_ifreq * inv_freq + self.lambda_pmi * inv_pair + self.lambda_burst * burst
        return score, inv_freq, burst

    def _select_edges(self, edge_records: List[Dict]) -> Tuple[List[Dict], float, float]:
        if not edge_records:
            return [], 0.0, 0.0
        if not self.rare_sampling:
            type_counts: Dict[int, int] = {}
            filtered: List[Dict] = []
            for rec in edge_records:
                etype = int(rec.get("etype", -1))
                count = type_counts.get(etype, 0)
                limit = max(self.max_edges_per_type, self.min_quota_per_type)
                if count >= limit:
                    continue
                type_counts[etype] = count + 1
                filtered.append(rec)
            drop_ratio = float(len(edge_records) - len(filtered)) / max(len(edge_records), 1)
            return filtered, drop_ratio, 0.0
        grouped: Dict[int, List[Dict]] = {}
        for rec in edge_records:
            etype = int(rec.get("etype", -1))
            score, inv_freq, burst = self._edge_score(rec)
            rec["score"] = score
            rec["burst"] = burst
            rec["rare_flag"] = 1.0 if inv_freq >= self._rare_threshold else 0.0
            grouped.setdefault(etype, []).append(rec)

        filtered: List[Dict] = []
        dropped = 0
        rare_kept = 0
        remainder: List[Dict] = []
        min_quota = max(self.min_quota_per_type, 0)

        for items in grouped.values():
            items.sort(key=lambda r: r["score"], reverse=True)
            keep = items[: min(min_quota, len(items))] if min_quota > 0 else []
            filtered.extend(keep)
            rare_kept += sum(int(item.get("rare_flag", 0.0) > 0.5) for item in keep)
            remainder.extend(items[len(keep) :])

        if self.max_edges_per_type <= 0:
            extra_budget = len(remainder)
        else:
            total_types = max(len(grouped), 1)
            target_total = self.max_edges_per_type * total_types
            extra_budget = max(target_total - len(filtered), 0)

        if extra_budget > 0 and remainder:
            remainder.sort(
                key=lambda r: (r.get("score", 0.0), r.get("rare_flag", 0.0), r.get("burst", 0.0)),
                reverse=True,
            )
            extras = remainder[:extra_budget]
            filtered.extend(extras)
            rare_kept += sum(int(item.get("rare_flag", 0.0) > 0.5) for item in extras)
            dropped = max(len(edge_records) - len(filtered), 0)
        else:
            dropped = max(len(edge_records) - len(filtered), 0)

        total_edges = len(edge_records)
        drop_ratio = float(dropped) / max(total_edges, 1)
        rare_ratio = float(rare_kept) / max(len(filtered), 1)
        return filtered, drop_ratio, rare_ratio