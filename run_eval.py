import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import yaml

import torch
from torch.utils.data import DataLoader

from src.io.dataset import DatasetConfig, KairosWindowDataset, collate_batch
from src.model.tcgt_one import ModelConfig, TCGTOne
from src.eval.ground_truth import labels_from_intervals, load_intervals
from src.eval.inference import InferenceConfig, InferenceEngine
from src.train.metrics import compute_metrics, interval_recall, precision_from_intervals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TCGT-One")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--days", type=str, default=None)
    parser.add_argument("--labels", type=str, help="JSON file mapping window_id to label", default=None)
    parser.add_argument("--intervals", type=str, help="JSON file with ground truth intervals", default=None)
    parser.add_argument("--output", type=str, default="scores.json")
    parser.add_argument("--metadata", action="store_true", help="Include node/bucket metadata in outputs")
    parser.add_argument(
        "--split",
        type=str,
        default="eval",
        choices=("train", "val", "eval", "test"),
        help="Dataset split configuration to evaluate",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    data_cfg = config["data"]
    model_cfg = config["model"]
    split = args.split
    day_key = f"{split}_days"
    days = args.days.split(",") if args.days else data_cfg.get(day_key, []) or data_cfg.get("eval_days", [])
    if not days:
        raise ValueError("No evaluation days specified")

    dataset_kwargs = {
        k: data_cfg.get(k)
        for k in DatasetConfig.__annotations__
        if k not in {"root", "idmap", "days", "split"}
    }
    include_key = f"{split}_include"
    exclude_key = f"{split}_exclude"
    if include_key in data_cfg:
        dataset_kwargs["include_ranges"] = data_cfg.get(include_key)
    if exclude_key in data_cfg:
        dataset_kwargs["exclude_ranges"] = data_cfg.get(exclude_key)
    if args.metadata:
        dataset_kwargs["include_metadata"] = True
    dataset = KairosWindowDataset(
        DatasetConfig(
            root=data_cfg["root"],
            idmap=data_cfg["idmap"],
            days=days,
            split=split,
            **{k: v for k, v in dataset_kwargs.items() if v is not None},
        )
    )
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_batch)

    model = TCGTOne(ModelConfig(**model_cfg))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = InferenceEngine(model.to(device), InferenceConfig(device=str(device)))
    results = engine.run(dataloader)
    threshold = engine.determine_threshold(results["scores"])

    output_payload = {
        "window_ids": results["window_ids"].tolist(),
        "scores": results["scores"].tolist(),
        "threshold": float(threshold),
    }
    if results.get("node_scores") is not None:
        output_payload["node_scores"] = [
            {"node_ids": rec["node_ids"].tolist(), "scores": rec["scores"].tolist()}
            for rec in results["node_scores"]
        ]
        for rec, raw in zip(output_payload["node_scores"], results["node_scores"]):
            if "node_type" in raw:
                rec["node_type"] = raw["node_type"].tolist()
            if "metadata" in raw:
                rec["metadata"] = raw["metadata"]
    if results.get("metadata") is not None:
        output_payload["window_context"] = [
            {
                "day": window_id[0],
                "start": window_id[1],
                "metadata": metadata,
            }
            for window_id, metadata in zip(results["window_ids"], results["metadata"])
        ]

    window_seconds = data_cfg.get("window_min", 15) * 60
    alarms = _build_alarms(results["window_ids"], results["scores"], threshold, window_seconds)
    merged = _merge_intervals(alarms)
    output_payload["alarms"] = [
        {"day": day, "start": start, "end": end, "score": score}
        for day, start, end, score in merged
    ]

    interval_dict = None
    if args.intervals:
        with open(args.intervals, "r", encoding="utf-8") as fp:
            interval_dict = load_intervals(json.load(fp))
    else:
        gt_cfg = data_cfg.get("ground_truth_intervals")
        if isinstance(gt_cfg, dict):
            interval_dict = load_intervals(gt_cfg)
        elif isinstance(gt_cfg, str):
            with open(gt_cfg, "r", encoding="utf-8") as fp:
                interval_dict = load_intervals(json.load(fp))

    label_map = None
    labels = None
    if interval_dict is not None:
        overlap = float(data_cfg.get("label_min_overlap", 0.0))
        label_map, labels = labels_from_intervals(
            results["window_ids"], interval_dict, window_seconds, min_overlap=overlap
        )
        output_payload["labels"] = dict(label_map)

    with open(args.output, "w", encoding="utf-8") as fp:
        json.dump(output_payload, fp, indent=2)

    _write_window_csv(Path(args.output), results)
    _write_alarm_csv(Path(args.output), merged)
    if results.get("metadata") is not None:
        _write_context_json(Path(args.output), results)

    metrics: Dict[str, float] = {}
    if args.labels:
        with open(args.labels, "r", encoding="utf-8") as fp:
            label_map = json.load(fp)
        labels = [label_map.get(str(wid), 0) for wid in results["window_ids"]]
    if labels is not None:
        positives = sum(int(v > 0) for v in labels)
        negatives = len(labels) - positives
        if positives > 0 and negatives > 0:
            metrics.update(compute_metrics(results["scores"], labels))

    if interval_dict is not None:
        recall = interval_recall([(d, s, e) for d, s, e, _ in merged], interval_dict)
        precision = precision_from_intervals([(d, s, e) for d, s, e, _ in merged], interval_dict)
        metrics.update({f"recall_{k}": v for k, v in recall.items()})
        metrics["precision"] = precision

    if metrics:
        print(json.dumps(metrics, indent=2))


def _build_alarms(
    window_ids: Iterable[Tuple[str, float]],
    scores: Iterable[float],
    threshold: float,
    window_seconds: float,
) -> List[tuple]:
    alarms: List[tuple] = []
    for (day, start_ts), score in zip(window_ids, scores):
        if score < threshold:
            continue
        start = float(start_ts)
        alarms.append((str(day), start, start + window_seconds, float(score)))
    return alarms


def _merge_intervals(alarms: List[tuple]) -> List[tuple]:
    if not alarms:
        return []
    alarms_sorted = sorted(alarms, key=lambda x: (x[0], x[1]))
    merged: List[tuple] = []
    current_day, start, end, score = alarms_sorted[0]
    for day, s, e, sc in alarms_sorted[1:]:
        if day == current_day and s <= end:
            end = max(end, e)
            score = max(score, sc)
        else:
            merged.append((current_day, start, end, score))
            current_day, start, end, score = day, s, e, sc
    merged.append((current_day, start, end, score))
    return merged


def _write_window_csv(output_path: Path, results: Dict[str, List]) -> None:
    csv_path = output_path.with_suffix(".windows.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["day", "start_ts", "score", "events", "edges"])
        volumes = results.get("volumes")
        for idx, (day, start_ts) in enumerate(results["window_ids"]):
            score = results["scores"][idx]
            events = volumes[idx][0] if volumes is not None else 0.0
            edges = volumes[idx][1] if volumes is not None else 0.0
            writer.writerow([day, start_ts, score, events, edges])


def _write_alarm_csv(output_path: Path, alarms: List[tuple]) -> None:
    if not alarms:
        return
    csv_path = output_path.with_suffix(".alarms.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["day", "start_ts", "end_ts", "score"])
        for day, start, end, score in alarms:
            writer.writerow([day, start, end, score])


def _write_context_json(output_path: Path, results: Dict[str, List]) -> None:
    json_path = output_path.with_suffix(".context.json")
    payload: List[Dict[str, object]] = []
    metadata = results.get("metadata") or []
    node_records = results.get("node_scores") or []
    for idx, window_id in enumerate(results["window_ids"]):
        entry: Dict[str, object] = {
            "day": window_id[0],
            "start": window_id[1],
            "score": results["scores"][idx],
        }
        if idx < len(metadata):
            entry["metadata"] = metadata[idx]
        if idx < len(node_records):
            entry["node_scores"] = node_records[idx]
        payload.append(entry)
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


if __name__ == "__main__":
    main()