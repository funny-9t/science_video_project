"""Local RoBERTa feature cache for frozen rubric evidence records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.encoders.step_rubric_evidence import ATTRIBUTES, PROMPT_VERSION, canonical_json


FEATURE_VERSION = "rubric-evidence-roberta-cls-v1"


def serialize_evidence(record: dict[str, Any]) -> str:
    evidence = record["evidence"]
    lines = [f"Attribute: {evidence['attribute']}"]
    for criterion in evidence["criteria"]:
        lines.extend([
            f"Criterion: {criterion['criterion_id']}",
            "Evidence: " + " | ".join(criterion["evidence_spans"]),
            "Analysis: " + criterion["analysis"],
        ])
    lines.append("Summary: " + evidence["summary"])
    return "\n".join(lines)


class RubricEvidenceFeatureEncoder:
    def __init__(self, model_path: str | Path, batch_size: int = 8, max_length: int = 512) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_path = Path(model_path)
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.model_path), local_files_only=True).to(self.device).eval()
        self.hidden_size = int(self.model.config.hidden_size)
        if self.hidden_size != 768:
            raise ValueError(f"Expected a 768-D Chinese-RoBERTa, got {self.hidden_size}")

    def encode_many(self, texts: list[str]) -> np.ndarray:
        result = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                tokens = self.tokenizer(texts[start:start + self.batch_size], return_tensors="pt", padding=True,
                                        truncation=True, max_length=self.max_length)
                tokens = {name: value.to(self.device) for name, value in tokens.items()}
                result.append(self.model(**tokens).last_hidden_state[:, 0, :].detach().cpu().float())
        values = torch.cat(result).numpy()
        if values.shape != (len(texts), 768) or not np.isfinite(values).all():
            raise ValueError("Invalid rubric evidence features")
        return values.astype(np.float32, copy=False)


def cache_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_complete_evidence(cache_path: str | Path, video_ids: list[str], expected_rubric_sha256: str,
                           expected_prompt_version: str = PROMPT_VERSION) -> dict[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, dict[str, Any]]] = {video_id: {} for video_id in video_ids}
    for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        video_id, attribute = str(item["video_id"]), str(item["attribute"])
        if video_id not in records or attribute not in ATTRIBUTES:
            raise ValueError("Evidence cache contains an unexpected video or attribute")
        if item["prompt_version"] != expected_prompt_version or item["rubric_sha256"] != expected_rubric_sha256:
            raise ValueError("Evidence cache prompt/rubric mismatch")
        if attribute in records[video_id]:
            raise ValueError("Duplicate evidence record")
        records[video_id][attribute] = item
    missing = [(video_id, attribute) for video_id, values in records.items() for attribute in ATTRIBUTES if attribute not in values]
    if missing:
        raise ValueError(f"Incomplete evidence cache; missing {len(missing)} entries")
    return records


def save_video_feature(destination: Path, video_id: str, features: dict[str, np.ndarray], rubric_version: str,
                       evidence_hash: str, encoder: Path, prompt_version: str = PROMPT_VERSION) -> None:
    payload = {"video_id": video_id, "rubric_version": rubric_version, "prompt_version": prompt_version,
               "evidence_cache_sha256": evidence_hash, "encoder": str(encoder.resolve()), "feature_version": FEATURE_VERSION,
               **{f"rubric_evidence_{attribute}_feat": torch.from_numpy(features[attribute]) for attribute in ATTRIBUTES}}
    torch.save(payload, destination)
