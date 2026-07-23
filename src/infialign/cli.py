from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .audit import grouped_summary, summarize_group
from .errors import InfiAlignError
from .io import load_records, save_json
from .pipeline import CurationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infialign",
        description="Curate heterogeneous reasoning data with auditable, group-aware operations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    curate = subparsers.add_parser("curate", help="Run the complete offline curation pipeline")
    curate.add_argument("--config", required=True, help="Path to a JSON pipeline configuration")

    summarize = subparsers.add_parser("summarize", help="Summarize a canonical dataset")
    summarize.add_argument("--input", required=True, help="Canonical JSON or JSONL file")
    summarize.add_argument("--output", help="Optional JSON report path")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "curate":
            audit = CurationPipeline.from_file(args.config).run()
            print(json.dumps(audit["stage_counts"], indent=2, sort_keys=True))
            return
        if args.command == "summarize":
            records = load_records(args.input)
            report = {
                "overall": summarize_group(records),
                "by_source": grouped_summary(records, "source_id"),
                "by_domain": grouped_summary(records, "domain"),
                "by_validator_route": grouped_summary(records, "validator_route"),
            }
            if args.output:
                save_json(report, Path(args.output))
            print(json.dumps(report, indent=2, sort_keys=True))
            return
    except (InfiAlignError, FileNotFoundError, ValueError, KeyError) as error:
        parser.error(str(error))

