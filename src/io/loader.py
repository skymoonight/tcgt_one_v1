"""Data loading utilities for day-level provenance graphs.

This module exposes :class:`DayGraphLoader` which reads parquet/arrow files
exported using the Kairos pipeline and maps raw identifiers to global integer
IDs.  The loader intentionally keeps the pandas dependency local so that we can
swap in an Arrow-native implementation later without touching callers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


@dataclass
class DayGraphLoader:
    """Load provenance graphs stored as per-day parquet files.

    Parameters
    ----------
    root:
        Directory that contains the ``nodes_YYYYMMDD.parquet`` and
        ``edges_YYYYMMDD.parquet`` files.
    idmap_path:
        Path to a serialized mapping between raw identifiers and global ``int64``
        identifiers.  The current implementation expects a ``pkl`` file storing
        a dictionary, but the :meth:`load_id_map` method can be overridden to
        support other formats.
    """

    root: str
    idmap_path: str

    def __post_init__(self) -> None:
        self.root_path = Path(self.root)
        if not self.root_path.exists():
            raise FileNotFoundError(f"Data root {self.root_path} does not exist")
        self._id_map: Dict[str, int] = self.load_id_map(Path(self.idmap_path))

    @staticmethod
    def load_id_map(path: Path) -> Dict[str, int]:
        """Load the raw identifier → ``int64`` mapping.

        The default implementation supports ``.pkl`` files produced by the
        legacy Kairos preprocessing pipeline.  The map is cached in-memory and
        re-used for every call to :meth:`load_day`.
        """

        if not path.exists():
            raise FileNotFoundError(f"ID map file {path} is missing")
        return pd.read_pickle(path)

    def load_day(self, yyyymmdd: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load the nodes and edges for a single day.

        Parameters
        ----------
        yyyymmdd:
            Date string (``YYYYMMDD``) that selects the parquet files.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            DataFrames for the nodes and edges.  The loader ensures that the
            ``node_id`` column in the node table and the ``src``/``dst`` columns
            in the edge table are mapped to the global ``int64`` identifiers.
        """

        node_path = self.root_path / f"nodes_{yyyymmdd}.parquet"
        edge_path = self.root_path / f"edges_{yyyymmdd}.parquet"
        if not node_path.exists():
            raise FileNotFoundError(f"Node file not found: {node_path}")
        if not edge_path.exists():
            raise FileNotFoundError(f"Edge file not found: {edge_path}")

        nodes_df = pd.read_parquet(node_path)
        edges_df = pd.read_parquet(edge_path)

        if "node_id" in nodes_df.columns:
            nodes_df = nodes_df.copy()
            nodes_df["node_id"] = nodes_df["node_id"].map(self._normalize_id)

        edges_df = edges_df.copy()
        edges_df["src"] = edges_df["src"].map(self._normalize_id)
        edges_df["dst"] = edges_df["dst"].map(self._normalize_id)

        return nodes_df, edges_df

    def _normalize_id(self, raw_id) -> int:
        if pd.isna(raw_id):
            raise ValueError("Encountered NaN node identifier while loading")
        if isinstance(raw_id, (int,)):
            return int(raw_id)
        try:
            return self._id_map[raw_id]
        except KeyError as exc:
            raise KeyError(f"Unknown raw identifier {raw_id!r} in ID map") from exc