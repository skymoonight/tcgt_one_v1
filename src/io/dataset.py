"""Dataset utilities bridging the loader and window builder."""
from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from math import inf
import json
import os
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .loader import DayGraphLoader
from .window_builder import WindowBuilder
from ..eval.ground_truth import parse_timestamp


@dataclass
class DatasetConfig:
    root: str
    idmap: str
    days: Iterable[str]
    precomputed_root: Optional[str] = None
    split: Optional[str] = None
    window_min: int = 15
    stride_min: int = 5
    time_bucket_sec: int = 5
    k_hop: int = 2
    max_edges_per_type: int = 8
    max_buckets: Optional[int] = None
    max_nodes: Optional[int] = None
    rare_sampling: bool = True
    lambda_ifreq: float = 0.6
    lambda_pmi: float = 0.3
    lambda_burst: float = 0.1
    min_quota_per_type: int = 1
    sketch_dim: int = 0
    max_cached_days: int = 1
    include_metadata: bool = False
    include_ranges: Optional[Mapping[str, Sequence[Any]]] = None
    exclude_ranges: Optional[Mapping[str, Sequence[Any]]] = None


def _normalise_range_map(
    mapping: Optional[Mapping[str, Sequence[Any]]]
) -> Dict[str, List[Tuple[Optional[float], Optional[float]]]]:
    """Convert user-provided range specifications to epoch-second tuples."""

    if not mapping:
        return {}

    normalised: Dict[str, List[Tuple[Optional[float], Optional[float]]]] = {}
    for day, raw_ranges in mapping.items():
        if raw_ranges is None:
            continue
        ranges_list: Sequence[Any]
        if isinstance(raw_ranges, Mapping):
            ranges_list = [raw_ranges]
        elif isinstance(raw_ranges, Sequence) and not isinstance(raw_ranges, (str, bytes)):
            ranges_list = raw_ranges
        else:
            raise ValueError(f"Ranges for {day!r} must be a sequence or mapping")

        parsed: List[Tuple[Optional[float], Optional[float]]] = []
        for entry in ranges_list:
            if entry is None:
                continue
            start_val: Optional[Any]
            end_val: Optional[Any]
            if isinstance(entry, Mapping):
                start_val = entry.get("start") or entry.get("begin")
                end_val = entry.get("end") or entry.get("stop")
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                start_val = entry[0] if len(entry) >= 1 else None
                end_val = entry[1] if len(entry) >= 2 else None
            else:
                raise ValueError(
                    "Intervals must be mappings with start/end or sequences of length ≥1"
                )

            start_ts = None
            end_ts = None
            if start_val not in (None, ""):
                start_ts = parse_timestamp(start_val)
            if end_val not in (None, ""):
                end_ts = parse_timestamp(end_val)
            if start_ts is not None and end_ts is not None and end_ts < start_ts:
                start_ts, end_ts = end_ts, start_ts
            parsed.append((start_ts, end_ts))
        if parsed:
            normalised[str(day)] = parsed
    return normalised


@dataclass
class _DayCache:
    samples: List[dict]
    generator: Optional[Iterator[dict]]
    base_idx: int = 0
    complete: bool = False


@dataclass
class _PrecomputedWindow:
    file: str
    start_ts: float


class KairosWindowDataset(Dataset):
    def __init__(self, cfg: DatasetConfig) -> None:
        self.cfg = cfg
        self.loader = DayGraphLoader(cfg.root, cfg.idmap)
        self.builder = WindowBuilder(
            window_min=cfg.window_min,
            stride_min=cfg.stride_min,
            time_bucket_sec=cfg.time_bucket_sec,
            k_hop=cfg.k_hop,
            max_edges_per_type=cfg.max_edges_per_type,
            max_buckets=cfg.max_buckets,
            max_nodes=cfg.max_nodes,
            rare_sampling=cfg.rare_sampling,
            lambda_ifreq=cfg.lambda_ifreq,
            lambda_pmi=cfg.lambda_pmi,
            lambda_burst=cfg.lambda_burst,
            min_quota_per_type=cfg.min_quota_per_type,
            sketch_dim=cfg.sketch_dim,
            include_metadata=cfg.include_metadata,
        )
        self.days: List[str] = list(cfg.days)
        self.max_cached_days = max(0, cfg.max_cached_days)
        self.window_span = float(self.builder.window_min * 60)
        self.include_ranges = _normalise_range_map(cfg.include_ranges)
        self.exclude_ranges = _normalise_range_map(cfg.exclude_ranges)
        self.precomputed_root = cfg.precomputed_root
        self.split = cfg.split
        self._indexed_days: List[str] = []
        self._day_offsets: List[int] = []
        self._day_counts: Dict[str, int] = {}
        self._total_windows = 0
        self._index_ready = False
        self._cache: "OrderedDict[str, _DayCache]" = OrderedDict()
        self._precomputed_windows: Dict[str, List[_PrecomputedWindow]] = {}

    def _window_overlaps(
        self, start_ts: float, end_ts: float, interval: Tuple[Optional[float], Optional[float]]
    ) -> bool:
        start_bound = -inf if interval[0] is None else float(interval[0])
        end_bound = inf if interval[1] is None else float(interval[1])
        return start_ts < end_bound and end_ts > start_bound

    def _should_include(self, day: str, start_ts: float) -> bool:
        end_ts = start_ts + self.window_span
        includes = self.include_ranges.get(day)
        if includes:
            if not any(self._window_overlaps(start_ts, end_ts, interval) for interval in includes):
                return False
        excludes = self.exclude_ranges.get(day)
        if excludes and any(self._window_overlaps(start_ts, end_ts, interval) for interval in excludes):
            return False
        return True

    def _ensure_index(self) -> None:
        if self._index_ready:
            return
        offsets: List[int] = []
        total = 0
        indexed_days: List[str] = []
        for day in self.days:
            if self.precomputed_root:
                windows = self._load_precomputed_windows(day)
                self._precomputed_windows[day] = windows
                count = len(windows)
            else:
                _, edges_df = self.loader.load_day(day)
                count = 0
                for window_start in self.builder.iterate_window_starts(edges_df):
                    if not self._should_include(day, float(window_start)):
                        continue
                    count += 1
                self._day_counts[day] = count
                del edges_df
            if count == 0:
                continue
            indexed_days.append(day)
            total += count
            offsets.append(total)
        self._indexed_days = indexed_days
        self._day_offsets = offsets
        self._total_windows = total
        self._index_ready = True

    def __len__(self) -> int:
        self._ensure_index()
        return self._total_windows

    def _fetch_sample_cached(self, day: str, local_idx: int) -> dict:
        cache = self._cache.get(day)
        if cache is None:
            nodes_df, edges_df = self.loader.load_day(day)
            generator = self.builder.build(nodes_df, edges_df)
            cache = _DayCache(samples=[], generator=generator, complete=False)
            self._cache[day] = cache
            while len(self._cache) > self.max_cached_days > 0:
                self._cache.popitem(last=False)
        else:
            # refresh LRU position
            self._cache.pop(day)
            self._cache[day] = cache

        if local_idx < cache.base_idx:
            return self._fetch_sample_transient(day, local_idx)

        offset = local_idx - cache.base_idx
        while len(cache.samples) <= offset and not cache.complete:
            if cache.generator is None:
                cache.complete = True
                break
            try:
                sample = next(cache.generator)
            except StopIteration:
                cache.generator = None
                cache.complete = True
                break
            window_start = float(sample["window_id"][1])
            if not self._should_include(day, window_start):
                continue
            sample["window_id"] = (day, sample["window_id"][1])
            cache.samples.append(sample)

        if offset >= len(cache.samples):
            raise IndexError("Local index exceeds cached samples")

        sample = cache.samples[offset]
        return sample

    def _fetch_sample_transient(self, day: str, local_idx: int) -> dict:
        nodes_df, edges_df = self.loader.load_day(day)
        collected = 0
        for sample in self.builder.build(nodes_df, edges_df):
            window_start = float(sample["window_id"][1])
            if not self._should_include(day, window_start):
                continue
            if collected == local_idx:
                sample["window_id"] = (day, sample["window_id"][1])
                return sample
            collected += 1
        raise IndexError("Local index exceeds available samples")

    def _locate(self, idx: int) -> Tuple[str, int]:
        self._ensure_index()
        if idx < 0 or idx >= self._total_windows:
            raise IndexError("Index out of range")
        day_pos = bisect_right(self._day_offsets, idx)
        if day_pos >= len(self._indexed_days):
            raise IndexError("Day index out of range")
        prev_total = 0 if day_pos == 0 else self._day_offsets[day_pos - 1]
        day = self._indexed_days[day_pos]
        local_idx = idx - prev_total
        return day, local_idx

    def __getitem__(self, idx: int) -> dict:
        day, local_idx = self._locate(idx)
        if self.precomputed_root:
            sample = self._load_precomputed_sample(day, local_idx)
        elif self.max_cached_days > 0:
            sample = self._fetch_sample_cached(day, local_idx)
        else:
            sample = self._fetch_sample_transient(day, local_idx)
        tensor_sample = {
            "window_id": sample["window_id"],
            "X_seq": torch.from_numpy(sample["X_seq"]).float(),
            "node_x": torch.from_numpy(sample["node_x"]).float(),
            "edge_index": torch.from_numpy(sample["edge_index"]).long(),
            "edge_type": torch.from_numpy(sample["edge_type"]).long(),
            "node_type": torch.from_numpy(sample["node_type"]).long(),
            "node_ids": torch.from_numpy(sample["node_ids"]).long(),
            "key_padding_mask": torch.from_numpy(sample["key_padding_mask"]).bool(),
            "graph_stats": torch.from_numpy(sample["graph_stats"]).float(),
            "node_last_t": torch.from_numpy(sample["node_last_t"]).float(),
        }
        if sample.get("edge_attr") is not None:
            tensor_sample["edge_attr"] = torch.from_numpy(sample["edge_attr"]).float()
        if sample.get("graph_sketch") is not None:
            tensor_sample["graph_sketch"] = torch.from_numpy(sample["graph_sketch"]).float()
        if sample.get("metadata") is not None:
            tensor_sample["metadata"] = sample["metadata"]
        return tensor_sample

    # ------------------------------------------------------------------
    # Precomputed window helpers

    def _load_precomputed_windows(self, day: str) -> List[_PrecomputedWindow]:
        if not self.precomputed_root:
            return []
        day_dir = self._resolve_precomputed_day_dir(day)
        index_path = os.path.join(day_dir, "index.json")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Precomputed index not found for {day}: {index_path}")
        with open(index_path, "r", encoding="utf-8") as fp:
            index_data = json.load(fp)
        windows: List[_PrecomputedWindow] = []
        for entry in index_data.get("windows", []):
            start_ts = float(entry.get("start", 0.0))
            if not self._should_include(day, start_ts):
                continue
            windows.append(_PrecomputedWindow(file=entry["file"], start_ts=start_ts))
        self._day_counts[day] = len(windows)
        return windows

    def _load_precomputed_sample(self, day: str, local_idx: int) -> dict:
        windows = self._precomputed_windows.get(day)
        if windows is None:
            windows = self._load_precomputed_windows(day)
            self._precomputed_windows[day] = windows
        if local_idx < 0 or local_idx >= len(windows):
            raise IndexError("Local index exceeds precomputed windows")
        info = windows[local_idx]
        day_dir = self._resolve_precomputed_day_dir(day)
        path = os.path.join(day_dir, info.file)
        with np.load(path, allow_pickle=True) as data:
            sample = {
                "window_id": (day, info.start_ts),
                "X_seq": np.asarray(data["X_seq"], dtype=np.float32),
                "node_x": np.asarray(data["node_x"], dtype=np.float32),
                "edge_index": np.asarray(data["edge_index"], dtype=np.int64),
                "edge_type": np.asarray(data["edge_type"], dtype=np.int64),
                "node_type": np.asarray(data["node_type"], dtype=np.int64),
                "node_ids": np.asarray(data["node_ids"], dtype=np.int64),
                "key_padding_mask": np.asarray(data["key_padding_mask"], dtype=np.bool_),
                "graph_stats": np.asarray(data["graph_stats"], dtype=np.float32),
                "node_last_t": np.asarray(data["node_last_t"], dtype=np.float32),
            }
            if "edge_attr" in data:
                sample["edge_attr"] = np.asarray(data["edge_attr"], dtype=np.float32)
            if "graph_sketch" in data:
                sample["graph_sketch"] = np.asarray(data["graph_sketch"], dtype=np.float32)
            if "metadata" in data:
                sample["metadata"] = data["metadata"].item()
        return sample

    def _resolve_precomputed_day_dir(self, day: str) -> str:
        assert self.precomputed_root is not None
        if self.split:
            split_dir = os.path.join(self.precomputed_root, self.split, day)
            if os.path.exists(os.path.join(split_dir, "index.json")):
                return split_dir
        fallback = os.path.join(self.precomputed_root, day)
        if os.path.exists(os.path.join(fallback, "index.json")):
            return fallback
        raise FileNotFoundError(
            f"Precomputed cache for {day} not found under {self.precomputed_root}"
        )


def collate_batch(batch: List[dict]) -> dict:
    max_nodes = max(item["node_x"].size(0) for item in batch)
    max_edges = max(item["edge_index"].size(1) for item in batch)
    seq = torch.stack([item["X_seq"] for item in batch], dim=0)
    key_padding = torch.stack([item["key_padding_mask"] for item in batch], dim=0)

    node_x = torch.zeros(len(batch), max_nodes, batch[0]["node_x"].size(-1))
    node_type = torch.full((len(batch), max_nodes), -1, dtype=torch.long)
    node_ids = torch.zeros(len(batch), max_nodes, dtype=torch.long)
    edge_index = torch.zeros(len(batch), 2, max_edges, dtype=torch.long)
    edge_type = torch.zeros(len(batch), max_edges, dtype=torch.long)

    node_last_t = torch.zeros(len(batch), max_nodes)
    for i, item in enumerate(batch):
        n = item["node_x"].size(0)
        e = item["edge_index"].size(1)
        node_x[i, :n] = item["node_x"]
        node_type[i, :n] = item["node_type"]
        node_ids[i, :n] = item["node_ids"]
        node_last_t[i, :n] = item["node_last_t"]
        edge_index[i, :, :e] = item["edge_index"]
        edge_type[i, :e] = item["edge_type"]

    batch_dict = {
        "window_id": [item["window_id"] for item in batch],
        "X_seq": seq,
        "node_x": node_x,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "node_type": node_type,
        "node_ids": node_ids,
        "node_last_t": node_last_t,
        "key_padding_mask": key_padding,
        "graph_stats": torch.stack([item["graph_stats"] for item in batch], dim=0),
    }
    if any("edge_attr" in item for item in batch):
        attr_dim = next(item["edge_attr"].size(-1) for item in batch if "edge_attr" in item)
        edge_attr = torch.zeros(len(batch), max_edges, attr_dim)
        for i, item in enumerate(batch):
            if "edge_attr" not in item:
                continue
            e = item["edge_index"].size(1)
            edge_attr[i, :e] = item["edge_attr"]
        batch_dict["edge_attr"] = edge_attr
    if any("graph_sketch" in item for item in batch):
        sketch_dim = next(
            item["graph_sketch"].size(-1) for item in batch if "graph_sketch" in item
        )
        sketches = torch.zeros(len(batch), sketch_dim)
        for i, item in enumerate(batch):
            if "graph_sketch" not in item:
                continue
            sketches[i, : item["graph_sketch"].size(-1)] = item["graph_sketch"]
        batch_dict["graph_sketch"] = sketches
    if any("metadata" in item for item in batch):
        batch_dict["metadata"] = [item.get("metadata") for item in batch]
    return batch_dict