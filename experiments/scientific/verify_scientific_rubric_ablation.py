"""Post-run integrity checks for a completed rubric R-series experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args(); out = args.output_dir
    completion = json.loads((out / "completion.json").read_text(encoding="utf-8"))
    config = json.loads((out / "experiment_manifest.json").read_text(encoding="utf-8"))
    preflight = json.loads((out / "preflight_integrity.json").read_text(encoding="utf-8"))
    if completion["training_api_requests"] != 0 or config["split_hash"] != "79413d21918a956716f230456b80aec037be51bfd1c6a412a8c0a30087a2a58f":
        raise SystemExit("Protocol integrity failure")
    if not preflight["passed"] or (preflight["split"]["train"], preflight["split"]["validation"]) != (492, 123):
        raise SystemExit("Preflight integrity failure")
    metrics = pd.read_csv(out / "metrics_all_seeds.csv")
    expected = {"r0", "r1"} | ({"r0c", "r1w"} if completion["control_triggered"] else set())
    if set(metrics.model) != expected or set(metrics.seed) != {42, 123, 2026}:
        raise SystemExit("Metrics models/seeds mismatch")
    print(json.dumps({"status": "passed", "case": completion["case"], "models": sorted(expected), "source_integrity": completion["source_integrity"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
