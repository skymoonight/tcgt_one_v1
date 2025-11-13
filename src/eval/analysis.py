"""Analysis utilities to highlight suspicious nodes and subgraphs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class SubgraphConfig:
    """Configuration controlling anomaly subgraph assembly."""

    seed_per_type: int = 3
    max_edges: int = 64
    neighbor_score_ratio: float = 0.3
    edge_score_ratio: float = 0.3
    min_node_score: float = 0.0
    min_subgraph_score: float = 0.0
    top_window_limit: int = 3


def topk_nodes(node_scores: np.ndarray, node_ids: Iterable[int], k: int) -> List[Tuple[int, float]]:
    order = np.argsort(node_scores)[::-1]
    results = []
    for idx in order[:k]:
        results.append((int(node_ids[idx]), float(node_scores[idx])))
    return results


def build_anomaly_subgraphs(
    node_info: Dict[int, Dict[str, object]],
    edge_info: Dict[Tuple[int, int, int], Dict[str, object]],
    bucket_context: Dict[Tuple[str, float], Sequence[Dict[str, object]]],
    cfg: SubgraphConfig,
) -> List[Dict[str, object]]:
    """Assemble contextualised anomaly subgraphs following the research recipe."""

    if not node_info:
        return []

    adjacency: Dict[int, List[Tuple[int, int, float]]] = {}
    max_edge_weight = 0.0
    for (src, dst, etype), info in edge_info.items():
        weight = float(info.get("max_score", 0.0))
        max_edge_weight = max(max_edge_weight, weight)
        adjacency.setdefault(src, []).append((dst, etype, weight))
        adjacency.setdefault(dst, []).append((src, etype, weight))

    seeds: List[Tuple[int, int]] = []
    type_to_nodes: Dict[int, List[Tuple[int, float]]] = {}
    for nid, info in node_info.items():
        ntype = int(info.get("type", -1))
        score = float(info.get("score", 0.0))
        if score < cfg.min_node_score:
            continue
        type_to_nodes.setdefault(ntype, []).append((nid, score))
    for ntype, entries in type_to_nodes.items():
        entries.sort(key=lambda item: item[1], reverse=True)
        for nid, _ in entries[: cfg.seed_per_type]:
            seeds.append((nid, ntype))

    if not seeds:
        return []

    edge_threshold = cfg.edge_score_ratio * max_edge_weight if max_edge_weight > 0 else 0.0
    summaries: List[Dict[str, object]] = []
    for seed_id, seed_type in seeds:
        seed_data = node_info.get(seed_id)
        if not seed_data:
            continue
        seed_score = float(seed_data.get("score", 0.0))
        neighbor_threshold = max(cfg.min_node_score, seed_score * cfg.neighbor_score_ratio)
        sub_nodes = {seed_id}
        for dst, etype, weight in adjacency.get(seed_id, []):
            target = node_info.get(dst)
            if not target:
                continue
            target_score = float(target.get("score", 0.0))
            if target_score >= neighbor_threshold or weight >= edge_threshold:
                sub_nodes.add(dst)

        if len(sub_nodes) == 1:
            continue

        sub_edges: List[Dict[str, object]] = []
        seen_edges = set()
        for src in list(sub_nodes):
            for dst, etype, _ in adjacency.get(src, []):
                if dst not in sub_nodes:
                    continue
                key = (src, dst, etype)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                info = edge_info.get(key)
                if not info:
                    continue
                edge_record = {
                    "src": src,
                    "dst": dst,
                    "etype": etype,
                    "weight": float(info.get("max_score", 0.0)),
                    "count": int(info.get("count", 0)),
                    "windows": _format_window_refs(info.get("windows"), cfg.top_window_limit),
                }
                sub_edges.append(edge_record)

        if not sub_edges:
            continue

        partitions = _split_large_subgraph(sub_nodes, sub_edges, cfg.max_edges)
        for nodes_subset, edges_subset in partitions:
            if not nodes_subset or not edges_subset:
                continue
            sub_score = sum(float(node_info[nid].get("score", 0.0)) for nid in nodes_subset)
            if sub_score < cfg.min_subgraph_score:
                continue

            window_refs = set()
            summary_nodes: List[Dict[str, object]] = []
            for nid in nodes_subset:
                info = node_info[nid]
                window_refs.update(info.get("window_refs", set()))
                summary_nodes.append(
                    {
                        "id": nid,
                        "score": float(info.get("score", 0.0)),
                        "type": int(info.get("type", -1)),
                        "metadata": info.get("metadata"),
                        "windows": _format_window_refs(info.get("top_windows"), cfg.top_window_limit),
                    }
                )

            window_list = sorted(
                ({"day": day, "start": float(start)} for day, start in window_refs),
                key=lambda item: (item["day"], item["start"]),
            )
            contexts = _gather_bucket_context(window_list, bucket_context, cfg.top_window_limit)
            summaries.append(
                {
                    "seed": seed_id,
                    "seed_type": seed_type,
                    "score": sub_score,
                    "nodes": summary_nodes,
                    "edges": edges_subset,
                    "windows": window_list[: cfg.top_window_limit],
                    "bucket_context": contexts,
                }
            )

    summaries.sort(key=lambda item: item["score"], reverse=True)
    return summaries


def _split_large_subgraph(nodes: Iterable[int], edges: List[Dict[str, object]], max_edges: int) -> List[Tuple[set[int], List[Dict[str, object]]]]:
    if max_edges <= 0 or len(edges) <= max_edges:
        return [ (set(nodes), edges) ]

    try:
        import networkx as nx  # type: ignore

        graph = nx.Graph()
        for node in nodes:
            graph.add_node(node)
        for edge in edges:
            graph.add_edge(edge["src"], edge["dst"], weight=edge.get("weight", 1.0))

        from networkx.algorithms.community import louvain_communities  # type: ignore

        communities = louvain_communities(graph, weight="weight")
        partitions: List[Tuple[set[int], List[Dict[str, object]]]] = []
        for community in communities:
            community_set = set(int(node) for node in community)
            community_edges = [
                edge for edge in edges if edge["src"] in community_set and edge["dst"] in community_set
            ]
            if not community_edges:
                continue
            partitions.extend(_chunk_edges(community_set, community_edges, max_edges))
        if partitions:
            return partitions
    except Exception:
        pass

    return _chunk_edges(set(nodes), edges, max_edges)


def _chunk_edges(nodes: Iterable[int], edges: List[Dict[str, object]], max_edges: int) -> List[Tuple[set[int], List[Dict[str, object]]]]:
    edges_sorted = sorted(edges, key=lambda item: item.get("weight", 0.0), reverse=True)
    partitions: List[Tuple[set[int], List[Dict[str, object]]]] = []
    for start in range(0, len(edges_sorted), max_edges):
        subset = edges_sorted[start : start + max_edges]
        subset_nodes = {int(edge["src"]) for edge in subset}.union(int(edge["dst"]) for edge in subset)
        partitions.append((subset_nodes, subset))
    return partitions


def _format_window_refs(source, limit: int) -> List[Dict[str, object]]:
    if not source:
        return []
    records: List[Dict[str, object]] = []
    if isinstance(source, list):
        items = source
    else:
        items = list(source)
    for entry in items:
        if isinstance(entry, dict):
            records.append(
                {
                    "day": str(entry.get("day")),
                    "start": float(entry.get("start", 0.0)),
                    "score": float(entry.get("score", 0.0)),
                }
            )
        elif isinstance(entry, tuple) and len(entry) >= 2:
            records.append({"day": str(entry[0]), "start": float(entry[1])})
    records.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return records[:limit]


def _gather_bucket_context(
    windows: List[Dict[str, object]],
    bucket_context: Dict[Tuple[str, float], Sequence[Dict[str, object]]],
    limit: int,
) -> List[Dict[str, object]]:
    contexts: List[Dict[str, object]] = []
    for window in windows[:limit]:
        key = (str(window["day"]), float(window["start"]))
        events = bucket_context.get(key)
        if not events:
            continue
        contexts.append({"window": key, "buckets": list(events)})
    return contexts