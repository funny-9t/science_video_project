"""Verify a frozen rubric evidence cache without any API request."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.encoders.step_rubric_evidence import ATTRIBUTES, RubricEvidenceExtractor, normalize_span
from src.encoders.step_rubric_evidence_features import read_complete_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubric", type=Path, required=True); parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--transcript-dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = __import__("pandas").read_csv(args.manifest, dtype={"video_id": str})
    extractor = RubricEvidenceExtractor(args.rubric, args.cache.parent, api_key=None)
    records = read_complete_evidence(args.cache, inputs.video_id.tolist(), extractor.rubric_sha256, extractor.prompt_version)
    mismatches = 0
    for row in inputs.itertuples(index=False):
        transcript = json.loads((args.transcript_dir / f"{row.video_id}.json").read_text(encoding="utf-8")).get("text", "")
        source = normalize_span(str(row.title or "") + "\n" + str(transcript or ""))
        for attribute in ATTRIBUTES:
            for criterion in records[str(row.video_id)][attribute]["evidence"]["criteria"]:
                for span in criterion["evidence_spans"]:
                    if not normalize_span(span) or normalize_span(span) not in source:
                        mismatches += 1
    if mismatches: raise SystemExit(f"Invalid empty normalized spans: {mismatches}")
    print(json.dumps({"status": "passed", "records": len(inputs) * len(ATTRIBUTES), "api_requests": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
