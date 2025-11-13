from __future__ import annotations

import argparse
import logging

from src.io.cadets_export import CadetsExportConfig, export_cadets_daily_graphs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build day-level CADETS parquet files using the legacy Kairos pipeline",
    )
    parser.add_argument("--output", required=True, help="Directory where parquet files will be written")
    parser.add_argument(
        "--days",
        required=True,
        help="Comma-separated list of days to export in YYYYMMDD format",
    )
    parser.add_argument("--idmap", default=None, help="Optional override for the raw→int64 idmap path")
    parser.add_argument(
        "--no-hierarchy",
        action="store_true",
        help="Disable storing hierarchy token strings on the exported nodes",
    )
    parser.add_argument(
        "--edge-types",
        default=None,
        help=(
            "Comma-separated list of edge types to retain (default: CADETS spec"
            " execute/unlink/.../other)"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    days = [day.strip() for day in args.days.split(",") if day.strip()]
    if not days:
        raise ValueError("At least one day must be provided via --days")

    edge_types = None
    if args.edge_types:
        edge_types = [etype.strip() for etype in args.edge_types.split(",") if etype.strip()]

    config = CadetsExportConfig(
        output_dir=args.output,
        days=days,
        idmap_path=args.idmap,
        include_edge_types=edge_types if edge_types is not None else None,
        store_hierarchy_tokens=not args.no_hierarchy,
    )
    export_cadets_daily_graphs(config)


if __name__ == "__main__":
    main()