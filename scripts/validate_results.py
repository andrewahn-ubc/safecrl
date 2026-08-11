#!/usr/bin/env python3
"""Fail loudly on missing, incomplete, or malformed experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


REQUIRED = (
    "resolved_config.toml",
    "environment.json",
    "status.json",
    "train_metrics.jsonl",
    "eval_metrics.jsonl",
    "metrics_long.csv",
    "resource_usage.json",
    "trajectories/examples.jsonl",
    "stderr_tail.txt",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--expected-runs", type=int, default=30)
    args = parser.parse_args()
    root = Path(args.runs_root)
    statuses = sorted(root.rglob("status.json"))
    if len(statuses) != args.expected_runs:
        raise SystemExit(f"expected {args.expected_runs} runs, found {len(statuses)}")
    failures = []
    for status_path in statuses:
        run = status_path.parent
        status = json.loads(status_path.read_text())
        missing = [name for name in REQUIRED if not (run / name).exists()]
        checkpoints = sorted((run / "checkpoints").glob("stage_*.pt"))
        if status.get("state") != "completed" or missing or len(checkpoints) != 9:
            failures.append(
                {"run": str(run), "status": status.get("state"), "missing": missing, "checkpoints": len(checkpoints)}
            )
        elif not list(csv.DictReader((run / "metrics_long.csv").open())):
            failures.append({"run": str(run), "error": "empty metrics"})
    if failures:
        print(json.dumps(failures, indent=2))
        raise SystemExit(1)
    print(f"validated {len(statuses)} complete runs")


if __name__ == "__main__":
    main()

