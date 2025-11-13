from __future__ import annotations

import argparse
import json
import yaml

from typing import Dict, Iterable, Tuple

from src.io.dataset import DatasetConfig, KairosWindowDataset
from src.eval.analysis import SubgraphConfig, build_anomaly_subgraphs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize anomaly graph")
    parser.add_argument("--config", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--scores", required=True, help="Inference output JSON")
    parser.add_argument(
        "--split",
        type=str,
        default="eval",
        choices=("train", "val", "eval", "test"),
        help="Dataset split used when loading cached windows",
    )
    parser.add_argument("--topk_nodes", type=float, default=0.05)
    parser.add_argument("--seed_per_type", type=int, default=3)
    parser.add_argument("--max_edges", type=int, default=64)
    parser.add_argument("--min_node_score", type=float, default=0.0)
    parser.add_argument("--min_subgraph_score", type=float, default=0.0)
    parser.add_argument("--neighbor_score_ratio", type=float, default=0.3)
    parser.add_argument("--edge_score_ratio", type=float, default=0.3)
    parser.add_argument("--top_window_limit", type=int, default=3)
    parser.add_argument("--output", type=str, default="summary.json")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def _push_top(container: list, item: Dict[str, object], limit: int) -> None:
    container.append(item)
    container.sort(key=lambda rec: rec.get("score", 0.0), reverse=True)
    deduped = []
    seen = set()
    for record in container:
        key = (record.get("day"), record.get("start"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
        if 0 < limit <= len(deduped):
            break
    container[:] = deduped if limit <= 0 else deduped[:limit]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]

    dataset_kwargs = {
        k: data_cfg.get(k)
        for k in DatasetConfig.__annotations__
        if k not in {"root", "idmap", "days", "split"}
    }
    split = args.split
    include_cfg = data_cfg.get("summary_include", data_cfg.get(f"{split}_include", data_cfg.get("eval_include")))
    exclude_cfg = data_cfg.get("summary_exclude", data_cfg.get(f"{split}_exclude", data_cfg.get("eval_exclude")))
    if include_cfg is not None:
        dataset_kwargs["include_ranges"] = include_cfg
    if exclude_cfg is not None:
        dataset_kwargs["exclude_ranges"] = exclude_cfg
    dataset_kwargs["include_metadata"] = True
    dataset = KairosWindowDataset(
        DatasetConfig(
            root=data_cfg["root"],
            idmap=data_cfg["idmap"],
            days=[args.day],
            split=split,
            **{k: v for k, v in dataset_kwargs.items() if v is not None},
        )
    )

    with open(args.scores, "r", encoding="utf-8") as fp:
        results = json.load(fp)

    window_ids = [tuple(item) for item in results["window_ids"]]
    node_results = results.get("node_scores", [])
    score_map = {tuple(wid): score for wid, score in zip(window_ids, results["scores"]) }
    node_map = {tuple(wid): rec for wid, rec in zip(window_ids, node_results)}

    node_summary: Dict[int, Dict[str, object]] = {}
    edge_summary: Dict[Tuple[int, int, int], Dict[str, object]] = {}
    bucket_context: Dict[Tuple[str, float], Iterable[Dict[str, object]]] = {}

    for idx in range(len(dataset)):
        sample = dataset[idx]
        wid = tuple(sample["window_id"])
        window_score = float(score_map.get(wid, 0.0))
        node_result = node_map.get(wid)
        node_score_lookup = {}
        node_meta_from_result: Dict[int, Dict[str, object]] = {}
        if node_result:
            node_ids_res = node_result.get("node_ids", [])
            node_scores_res = node_result.get("scores", [])
            node_score_lookup = {
                int(nid): float(score)
                for nid, score in zip(node_ids_res, node_scores_res)
            }
            metadata_res = node_result.get("metadata") or {}
            node_meta_from_result = {int(k): v for k, v in metadata_res.items() if v}

        metadata = sample.get("metadata") or {}
        node_meta_map = {int(k): v for k, v in (metadata.get("nodes") or {}).items() if v}
        bucket_events = metadata.get("bucket_events") or []
        bucket_context[(str(wid[0]), float(wid[1]))] = bucket_events

        node_ids = sample["node_ids"].cpu().numpy()
        node_types = sample["node_type"].cpu().numpy()
        edge_index = sample["edge_index"].cpu().numpy()
        edge_type = sample["edge_type"].cpu().numpy()

        for n_idx, node_id in enumerate(node_ids):
            node_id_int = int(node_id)
            node_type_int = int(node_types[n_idx])
            score = node_score_lookup.get(node_id_int, window_score)
            entry = node_summary.setdefault(
                node_id_int,
                {
                    "score": score,
                    "type": node_type_int,
                    "metadata": None,
                    "top_windows": [],
                    "window_refs": set(),
                },
            )
            if score > float(entry.get("score", 0.0)):
                entry["score"] = score
            if entry.get("metadata") is None:
                meta = node_meta_map.get(node_id_int) or node_meta_from_result.get(node_id_int)
                if meta:
                    entry["metadata"] = meta
            else:
                meta = node_meta_map.get(node_id_int)
                if meta:
                    merged = dict(entry["metadata"])
                    merged.update(meta)
                    entry["metadata"] = merged
            entry.setdefault("top_windows", [])
            _push_top(
                entry["top_windows"],
                {"day": str(wid[0]), "start": float(wid[1]), "score": score},
                args.top_window_limit,
            )
            entry.setdefault("window_refs", set()).add((str(wid[0]), float(wid[1])))

        for e_idx in range(edge_index.shape[1]):
            src_local = int(edge_index[0, e_idx])
            dst_local = int(edge_index[1, e_idx])
            if src_local >= len(node_ids) or dst_local >= len(node_ids):
                continue
            src = int(node_ids[src_local])
            dst = int(node_ids[dst_local])
            etype = int(edge_type[e_idx])
            key = (src, dst, etype)
            record = edge_summary.setdefault(
                key,
                {
                    "max_score": window_score,
                    "count": 0,
                    "windows": [],
                },
            )
            record["max_score"] = max(float(record.get("max_score", 0.0)), window_score)
            record["count"] = int(record.get("count", 0)) + 1
            _push_top(
                record["windows"],
                {"day": str(wid[0]), "start": float(wid[1]), "score": window_score},
                args.top_window_limit,
            )

    sorted_nodes = sorted(
        ((nid, float(info.get("score", 0.0))) for nid, info in node_summary.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    top_n = max(1, int(len(sorted_nodes) * args.topk_nodes))
    top_nodes = sorted_nodes[:top_n]

    subgraph_cfg = SubgraphConfig(
        seed_per_type=args.seed_per_type,
        max_edges=args.max_edges,
        neighbor_score_ratio=args.neighbor_score_ratio,
        edge_score_ratio=args.edge_score_ratio,
        min_node_score=args.min_node_score,
        min_subgraph_score=args.min_subgraph_score,
        top_window_limit=args.top_window_limit,
    )
    summary_subgraphs = build_anomaly_subgraphs(node_summary, edge_summary, bucket_context, subgraph_cfg)

    with open(args.output, "w", encoding="utf-8") as fp:
        json.dump({
            "top_nodes": top_nodes,
            "subgraphs": summary_subgraphs,
            "config": {
                "seed_per_type": args.seed_per_type,
                "max_edges": args.max_edges,
                "min_node_score": args.min_node_score,
                "min_subgraph_score": args.min_subgraph_score,
                "neighbor_score_ratio": args.neighbor_score_ratio,
                "edge_score_ratio": args.edge_score_ratio,
                "top_window_limit": args.top_window_limit,
            },
        }, fp, indent=2)


if __name__ == "__main__":
    main()