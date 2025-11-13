from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import yaml

from src.io.dataset import DatasetConfig, _normalise_range_map
from src.io.loader import DayGraphLoader
from src.io.window_builder import WindowBuilder


ALL_SPLITS = ("train", "val", "eval", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute window caches for TCGT-One")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration")
    parser.add_argument(
        "--days",
        type=str,
        default=None,
        help="Comma separated list of days to precompute. Defaults to the selected split",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override for the precomputed cache directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=ALL_SPLITS + ("all",),
        help=(
            "Dataset split whose include/exclude ranges should be used. "
            "Use 'all' to precompute every configured split in one pass."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute windows even if a cache for the day already exists",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def should_include(
    day: str,
    start_ts: float,
    include_ranges: dict[str, List[Tuple[float | None, float | None]]],
    exclude_ranges: dict[str, List[Tuple[float | None, float | None]]],
    window_span: float,
) -> bool:
    end_ts = start_ts + window_span

    def overlaps(interval: Tuple[float | None, float | None]) -> bool:
        start_bound = -np.inf if interval[0] is None else float(interval[0])
        end_bound = np.inf if interval[1] is None else float(interval[1])
        return start_ts < end_bound and end_ts > start_bound

    includes = include_ranges.get(day)
    if includes:
        if not any(overlaps(interval) for interval in includes):
            return False
    excludes = exclude_ranges.get(day)
    if excludes and any(overlaps(interval) for interval in excludes):
        return False
    return True


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        for item in path.iterdir():
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                ensure_empty_dir(item)
                item.rmdir()
    else:
        path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    data_cfg = config["data"]
    split = args.split
    if args.days and split == "all":
        raise ValueError("--days cannot be combined with --split all")

    split_targets: dict[str, List[str]] = {}
    if args.days:
        split_targets[split] = [day.strip() for day in args.days.split(",") if day.strip()]
    elif split == "all":
        for key in ALL_SPLITS:
            day_list = [day for day in data_cfg.get(f"{key}_days", []) or []]
            if day_list:
                split_targets[key] = day_list
    else:
        day_list = [day for day in data_cfg.get(f"{split}_days", []) or []]
        if day_list:
            split_targets[split] = day_list

    if not split_targets:
        raise ValueError("No days provided for precomputation")

    output_dir = Path(args.output or data_cfg.get("precomputed_root") or "./precomputed_windows")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_kwargs = {
        k: data_cfg.get(k)
        for k in DatasetConfig.__annotations__
        if k not in {"root", "idmap", "days", "precomputed_root", "split"}
    }

    builder = WindowBuilder(
        window_min=dataset_kwargs.get("window_min", 15),
        stride_min=dataset_kwargs.get("stride_min", 5),
        time_bucket_sec=dataset_kwargs.get("time_bucket_sec", 5),
        k_hop=dataset_kwargs.get("k_hop", 2),
        max_edges_per_type=dataset_kwargs.get("max_edges_per_type", 8),
        max_buckets=dataset_kwargs.get("max_buckets"),
        max_nodes=dataset_kwargs.get("max_nodes"),
        rare_sampling=dataset_kwargs.get("rare_sampling", True),
        lambda_ifreq=dataset_kwargs.get("lambda_ifreq", 0.6),
        lambda_pmi=dataset_kwargs.get("lambda_pmi", 0.3),
        lambda_burst=dataset_kwargs.get("lambda_burst", 0.1),
        min_quota_per_type=dataset_kwargs.get("min_quota_per_type", 1),
        sketch_dim=dataset_kwargs.get("sketch_dim", 0),
        include_metadata=dataset_kwargs.get("include_metadata", False),
    )
    loader = DayGraphLoader(data_cfg["root"], data_cfg["idmap"])
    window_span = builder.window_min * 60

    for split_name, split_days in split_targets.items():
        include_ranges = _normalise_range_map(data_cfg.get(f"{split_name}_include"))
        exclude_ranges = _normalise_range_map(data_cfg.get(f"{split_name}_exclude"))
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for day in split_days:
            day_dir = split_dir / day
            index_path = day_dir / "index.json"
            if not args.force and index_path.exists():
                print(f"Skipping {split_name}:{day} – cache already present at {day_dir}")
                continue

            nodes_df, edges_df = loader.load_day(day)
            ensure_empty_dir(day_dir)

            windows_meta: List[dict] = []
            generator = builder.build(nodes_df, edges_df)
            window_idx = 0
            for sample in generator:
                start_ts = float(sample["window_id"][1])
                if include_ranges or exclude_ranges:
                    if not should_include(day, start_ts, include_ranges, exclude_ranges, window_span):
                        continue

                sample_file = day_dir / f"window_{window_idx:05d}.npz"
                arrays = {
                    "X_seq": sample["X_seq"].astype(np.float32, copy=False),
                    "node_x": sample["node_x"].astype(np.float32, copy=False),
                    "edge_index": sample["edge_index"].astype(np.int64, copy=False),
                    "edge_type": sample["edge_type"].astype(np.int64, copy=False),
                    "node_type": sample["node_type"].astype(np.int64, copy=False),
                    "node_ids": sample["node_ids"].astype(np.int64, copy=False),
                    "key_padding_mask": sample["key_padding_mask"].astype(np.bool_, copy=False),
                    "graph_stats": sample["graph_stats"].astype(np.float32, copy=False),
                    "node_last_t": sample["node_last_t"].astype(np.float32, copy=False),
                }
                if sample.get("edge_attr") is not None:
                    arrays["edge_attr"] = sample["edge_attr"].astype(np.float32, copy=False)
                if sample.get("graph_sketch") is not None:
                    arrays["graph_sketch"] = sample["graph_sketch"].astype(np.float32, copy=False)
                if sample.get("metadata") is not None:
                    arrays["metadata"] = np.array([sample["metadata"]], dtype=object)

                np.savez_compressed(sample_file, **arrays)
                windows_meta.append({"file": sample_file.name, "start": start_ts})
                window_idx += 1

            with open(index_path, "w", encoding="utf-8") as fp:
                json.dump({"day": day, "windows": windows_meta}, fp, ensure_ascii=False, indent=2)
            print(f"Precomputed {len(windows_meta)} windows for {split_name}:{day} -> {day_dir}")


if __name__ == "__main__":
    main()