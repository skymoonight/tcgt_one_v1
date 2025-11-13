"""Utilities to export CADETS day-level graphs using the legacy Kairos pipeline."""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd

from DARPA.CADETS_E3 import embedding as cadets_embedding
from DARPA.CADETS_E3 import kairos_utils as cadets_utils
from DARPA.CADETS_E3 import create_database as cadets_db
from DARPA.CADETS_E3.config import (
    CADETS_EDGE_TYPES as CONFIG_EDGE_TYPES,
    include_edge_type as DEFAULT_EDGE_TYPES,
    rel2id as REL2ID,
)

LOGGER = logging.getLogger(__name__)

_NODE_TYPE_CODES = {
    "process": 0,
    "pipe": 1,
    "file": 2,
    "flow": 3,
    "file_dir": 4,
    "socket": 5,
    "file_block": 6,
    "file_char": 7,
    "file_link": 8,
    "memory": 9,
    "srcsink": 10,
    "unit": 11,
}

_RAW_TO_CANONICAL_NODE_TYPE = {
    "process": "process",
    "subject": "process",
    "SUBJECT_PROCESS": "process",
    "SUBJECT_UNIT": "unit",
    "unit": "unit",
    "file": "file",
    "FILE_OBJECT_FILE": "file",
    "FILE_OBJECT_DIR": "file_dir",
    "FILE_OBJECT_UNIX_SOCKET": "socket",
    "FILE_OBJECT_BLOCK": "file_block",
    "FILE_OBJECT_CHAR": "file_char",
    "FILE_OBJECT_LINK": "file_link",
    "file_dir": "file_dir",
    "file_block": "file_block",
    "file_char": "file_char",
    "file_link": "file_link",
    "pipe": "pipe",
    "namedpipe": "pipe",
    "UnnamedPipeObject": "pipe",
    "MemoryObject": "memory",
    "memory": "memory",
    "flow": "flow",
    "netflow": "flow",
    "NetFlowObject": "flow",
    "socket": "socket",
    "SRCSINK_UNKNOWN": "srcsink",
    "srcsink": "srcsink",
}

if CONFIG_EDGE_TYPES:
    CADETS_EDGE_TYPES = tuple(CONFIG_EDGE_TYPES)
else:
    # Fallback for environments where the extended list is unavailable.
    CADETS_EDGE_TYPES = (
        "EVENT_READ",
        "EVENT_MMAP",
        "EVENT_CLOSE",
        "EVENT_OPEN",
        "EVENT_LSEEK",
        "EVENT_WRITE",
        "EVENT_EXECUTE",
        "EVENT_SENDTO",
        "EVENT_RECVFROM",
        "EVENT_CONNECT",
        "EVENT_UNLINK",
        "EVENT_MODIFY_FILE_ATTRIBUTES",
        "EVENT_ACCEPT",
        "EVENT_RENAME",
        "EVENT_LINK",
        "EVENT_CREATE_OBJECT",
        "EVENT_TRUNCATE",
        "EVENT_RECVMSG",
        "EVENT_FCNTL",
        "EVENT_SENDMSG",
        "EVENT_CHANGE_PRINCIPAL",
        "EVENT_MODIFY_PROCESS",
        "EVENT_FORK",
        "EVENT_FLOWS_TO",
        "EVENT_EXIT",
        "EVENT_SIGNAL",
        "EVENT_OTHER",
    )


def _default_rel2id() -> Dict[str, int]:
    return {k: v for k, v in REL2ID.items() if isinstance(k, str)}


@dataclass
class CadetsExportConfig:
    """Configuration describing how to materialize day-level CADETS graphs."""

    output_dir: str
    days: Sequence[str]
    idmap_path: str | None = None
    include_edge_types: Sequence[str] | None = field(default=None)
    rel2id: Dict[str, int] = field(default_factory=_default_rel2id)
    store_hierarchy_tokens: bool = True

    def __post_init__(self) -> None:
        if self.include_edge_types is None:
            # Prefer the CADETS list provided in the experiment spec, but
            # fall back to the legacy Kairos defaults if necessary.
            if CADETS_EDGE_TYPES:
                self.include_edge_types = tuple(CADETS_EDGE_TYPES)
            else:
                self.include_edge_types = tuple(DEFAULT_EDGE_TYPES)
        missing = [etype for etype in self.include_edge_types if etype not in self.rel2id]
        if missing:
            LOGGER.warning(
                "Edge types %s are not present in rel2id; they will receive etype=-1",
                ", ".join(sorted(missing)),
            )

    def output_path(self) -> Path:
        return Path(self.output_dir)

    def resolve_idmap_path(self) -> Path:
        if self.idmap_path:
            return Path(self.idmap_path)
        return self.output_path() / "global_ids.pkl"


def export_cadets_daily_graphs(cfg: CadetsExportConfig) -> None:
    """Export per-day graphs to parquet by reusing Kairos preprocessing modules."""

    if not cfg.days:
        raise ValueError("CadetsExportConfig.days must contain at least one day")

    output_dir = cfg.output_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    idmap_path = cfg.resolve_idmap_path()
    idmap_path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Connecting to CADETS database via kairos_utils")
    cur, connect = cadets_utils.init_database_connection()
    try:
        LOGGER.info("Loading global node identifier mapping")
        nodeid2msg = cadets_utils.gen_nodeid2msg(cur=cur)
        raw_to_int: Dict[str, int] = {
            raw_id: idx for raw_id, idx in nodeid2msg.items() if isinstance(raw_id, str) and isinstance(idx, int)
        }
        with idmap_path.open("wb") as fp:
            pickle.dump(raw_to_int, fp)
        LOGGER.info("Saved raw→int64 id map to %s", idmap_path)

        int_to_meta: Dict[int, Dict[str, str]] = {
            idx: meta for idx, meta in nodeid2msg.items() if isinstance(idx, int) and isinstance(meta, dict)
        }
        int_to_raw: Dict[int, str] = {idx: raw for raw, idx in raw_to_int.items()}

        for day in cfg.days:
            LOGGER.info("Processing day %s", day)
            edges = _fetch_edges(cur, day, cfg.include_edge_types, cfg.rel2id)
            if not edges:
                LOGGER.warning("No edges found for %s; skipping parquet export", day)
                continue
            node_ids = sorted({rec["src"] for rec in edges}.union({rec["dst"] for rec in edges}))
            nodes_df = _build_nodes(
                node_ids,
                int_to_meta,
                int_to_raw,
                cfg.store_hierarchy_tokens,
            )
            if nodes_df.empty:
                LOGGER.warning("No nodes matched for %s; skipping", day)
                continue

            edges_df = pd.DataFrame(edges)
            edges_df["src"] = edges_df["src"].astype("int64")
            edges_df["dst"] = edges_df["dst"].astype("int64")
            edges_df["etype"] = edges_df["etype"].astype("int16")
            edges_df["t"] = edges_df["t"].astype("float64")
            edges_df["timestamp_ns"] = edges_df["timestamp_ns"].astype("int64")
            edges_df["day"] = edges_df["day"].astype("int64")
            edges_df["was_reversed"] = edges_df["was_reversed"].astype(bool)
            if "bytes" in edges_df.columns:
                edges_df["bytes"] = edges_df["bytes"].fillna(0.0).astype("float64")
            else:
                edges_df["bytes"] = 0.0

            nodes_path = output_dir / f"nodes_{day}.parquet"
            edges_path = output_dir / f"edges_{day}.parquet"
            nodes_df.to_parquet(nodes_path, index=False)
            edges_df.to_parquet(edges_path, index=False)
            LOGGER.info("Wrote %s nodes and %s edges for %s", len(nodes_df), len(edges_df), day)
    finally:
        cur.close()
        connect.close()


def _fetch_edges(
    cur,
    day: str,
    include_edge_types: Sequence[str],
    rel2id: Dict[str, int],
) -> List[Dict[str, int | float | str]]:
    start_dt = datetime.strptime(day, "%Y%m%d")
    end_dt = start_dt + timedelta(days=1)
    start_ns = cadets_utils.datetime_to_ns_time_US(start_dt.strftime("%Y-%m-%d %H:%M:%S"))
    end_ns = cadets_utils.datetime_to_ns_time_US(end_dt.strftime("%Y-%m-%d %H:%M:%S"))

    cur.execute(
        """
        SELECT * FROM event_table
        WHERE timestamp_rec >= %s AND timestamp_rec < %s
        ORDER BY timestamp_rec;
        """,
        (start_ns, end_ns),
    )
    rows = cur.fetchall()
    column_names = [desc.name for desc in cur.description]
    try:
        size_idx = column_names.index("size_bytes")
    except ValueError:
        size_idx = None

    allowed_types = set(include_edge_types)
    reversed_types = set(getattr(cadets_db, "edge_reversed", ()))
    edges: List[Dict[str, int | float | str]] = []
    for row in rows:
        relation = row[2]
        if allowed_types and relation not in allowed_types:
            continue
        src = int(row[1])
        dst = int(row[4])
        timestamp_ns = int(row[5])
        size_val = None
        if size_idx is not None and size_idx < len(row):
            size_field = row[size_idx]
            if size_field is not None:
                try:
                    size_val = float(size_field)
                except (TypeError, ValueError):
                    size_val = None
        relation_norm = relation.lower()
        if relation_norm.startswith("event_"):
            relation_norm = relation_norm[6:]
        edges.append(
            {
                "src": src,
                "dst": dst,
                "etype": int(rel2id.get(relation, -1)),
                "etype_raw": relation,
                "etype_name": relation_norm,
                "timestamp_ns": timestamp_ns,
                "t": timestamp_ns / 1e9,
                "day": int(day),
                "was_reversed": relation in reversed_types,
                "bytes": size_val,
            }
        )
    return edges


def _build_nodes(
    node_ids: Iterable[int],
    int_to_meta: Dict[int, Dict[str, str]],
    int_to_raw: Dict[int, str],
    store_hierarchy_tokens: bool,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for node_id in node_ids:
        meta = int_to_meta.get(int(node_id))
        if not meta:
            continue
        if len(meta) != 1:
            node_type, raw_value = next(iter(meta.items()))
        else:
            node_type, raw_value = next(iter(meta.items()))
        canonical_type = _RAW_TO_CANONICAL_NODE_TYPE.get(node_type, None)
        if canonical_type is None:
            LOGGER.debug("Skipping unsupported node type %s for node %s", node_type, node_id)
            continue
        row: Dict[str, object] = {
            "node_id": int(node_id),
            "type_raw": node_type,
            "type_name": canonical_type,
            "type": _NODE_TYPE_CODES.get(canonical_type, -1),
            "raw_id": int_to_raw.get(int(node_id), ""),
        }
        row.update(_parse_node_attributes(node_type, canonical_type, raw_value))
        if store_hierarchy_tokens:
            row["hierarchy_token"] = _hierarchy_token(node_type, canonical_type, raw_value)
        rows.append(row)

    nodes_df = pd.DataFrame(rows)
    if nodes_df.empty:
        return nodes_df
    nodes_df["node_id"] = nodes_df["node_id"].astype("int64")
    nodes_df["type"] = nodes_df["type"].astype("int8")
    if "port" in nodes_df.columns:
        nodes_df["port"] = nodes_df["port"].astype("Int64")
    return nodes_df


def _parse_node_attributes(node_type: str, canonical_type: str, raw_value: str) -> Dict[str, object]:
    attrs: Dict[str, object] = {"raw_value": raw_value}
    if canonical_type in {"file", "file_dir", "file_block", "file_char", "file_link"}:
        attrs["path"] = raw_value
    elif canonical_type == "process":
        exe_path = raw_value
        cmdline = None
        try:
            payload = json.loads(raw_value)
            if isinstance(payload, dict):
                exe_path = payload.get("exec_path") or exe_path
                cmdline = payload.get("cmdline") or cmdline
                attrs["raw_value"] = payload.get("exec_path") or payload.get("cmdline") or raw_value
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
        attrs["exe_path"] = exe_path
        attrs["cmdline"] = cmdline or exe_path
    elif canonical_type == "flow":
        attrs["path"] = f"netflow://{raw_value}"
        attrs["cmdline"] = raw_value
        local, remote = raw_value.split("->") if "->" in raw_value else (raw_value, "")
        local_ip, local_port = _split_endpoint(local)
        remote_ip, remote_port = _split_endpoint(remote)
        if local_ip:
            attrs["local_ip"] = local_ip
        if local_port is not None:
            attrs["local_port"] = local_port
        if remote_ip:
            attrs["ip"] = remote_ip
            attrs["remote_ip"] = remote_ip
        if remote_port is not None:
            attrs["port"] = remote_port
            attrs["remote_port"] = remote_port
    elif canonical_type in {"pipe", "socket", "memory", "srcsink", "unit"}:
        attrs["path"] = raw_value
        attrs["cmdline"] = raw_value
    return attrs


def _split_endpoint(endpoint: str) -> tuple[str | None, int | None]:
    endpoint = endpoint.strip()
    if not endpoint:
        return None, None
    if ":" in endpoint:
        host, port = endpoint.split(":", 1)
    else:
        host, port = endpoint, ""
    host = host.strip() or None
    port_val: int | None
    try:
        port_val = int(port) if port else None
    except ValueError:
        port_val = None
    return host, port_val


def _hierarchy_token(node_type: str, canonical_type: str, raw_value: str) -> str:
    if not raw_value:
        return canonical_type or node_type
    if canonical_type == "flow":
        endpoint = raw_value.split("->")[-1]
        ip_port = endpoint.split(":")[0] if endpoint else raw_value.split(":")[0]
        tokens = ["netflow"] + cadets_embedding.ip2higlist(ip_port)
    else:
        tokens = [canonical_type or node_type] + cadets_embedding.path2higlist(raw_value)
    return cadets_embedding.list2str(tokens)