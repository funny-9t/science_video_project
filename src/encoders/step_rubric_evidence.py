"""Frozen Rubric-guided evidence extraction for the Scientific Branch only."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any


PROMPT_VERSION = "rubric-evidence-v1"
DEFAULT_MODEL = "deepseek-v4-pro"
ATTRIBUTES = ("science_info", "topic_importance", "science_access", "content_interest")
FORBIDDEN_OUTPUT_KEYS = {
    "score", "scores", "rating", "grade", "quality", "prediction", "label",
    "overall_quality", "factuality_score", "correctness_score",
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize_span(value: str) -> str:
    """Fixed exact-match normalization: remove whitespace and common punctuation only."""
    return re.sub(r"[\s\u3000，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]{}<>《》]", "", value)


def parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Response contains no complete JSON object") from error
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Evidence response must be a JSON object")
    return value


class RubricEvidenceExtractor:
    """Generate schema-validated, traceable evidence with an append-only cache."""

    def __init__(self, rubric_path: str | Path, cache_dir: str | Path, api_key: str | None = None,
                 model: str = DEFAULT_MODEL, max_retries: int = 3, request_timeout: float = 120.0,
                 json_only_recovery: bool = False) -> None:
        self.rubric_path = Path(rubric_path)
        self.rubric = json.loads(self.rubric_path.read_text(encoding="utf-8"))
        self.rubric_version = str(self.rubric["rubric_version"])
        self.prompt_version = str(self.rubric.get("prompt_version", PROMPT_VERSION))
        self.level_order = tuple(self.rubric.get("level_order", ("high", "medium", "low")))
        if not self.level_order:
            raise ValueError("Rubric level_order must not be empty")
        self.rubric_sha256 = hashlib.sha256(self.rubric_path.read_bytes()).hexdigest()
        self.model = model
        self.max_retries = max_retries
        self.json_only_recovery = json_only_recovery
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / str(self.rubric.get("cache_filename", "rubric_evidence_v1.jsonl"))
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()
        self.client = None
        if api_key:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=request_timeout, max_retries=0)

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = str(item.get("cache_key", ""))
            if not key:
                raise ValueError("Evidence cache record missing cache_key")
            if key in self._cache:
                raise ValueError(f"Duplicate evidence cache key: {key}")
            self._cache[key] = item

    def _criteria(self, attribute: str) -> list[dict[str, str]]:
        if attribute not in ATTRIBUTES:
            raise ValueError(f"Unsupported attribute: {attribute}")
        result: list[dict[str, str]] = []
        for level in self.level_order:
            for criterion in self.rubric[attribute][level]:
                result.append({key: str(value) for key, value in criterion.items()})
        return result

    def _attribute_context(self, attribute: str) -> dict[str, Any]:
        spec = self.rubric[attribute]
        return {key: spec[key] for key in ("standard_section", "standard_dimension", "scope_limit", "decision_rules") if key in spec}

    def cache_key(self, video_id: str, attribute: str, title: str, transcript: str) -> str:
        value = "\0".join((self.prompt_version, self.model, self.rubric_version, str(video_id), attribute, title, transcript))
        return sha256_text(value)

    def _prompt(self, attribute: str, title: str, transcript: str) -> str:
        criteria = self._criteria(attribute)
        return f"""You are an evidence extractor for one scientific-video evaluation attribute. Extract only evidence traceable to the supplied title or transcript. Do not judge the video, give a score, predict an annotation, assign a high/medium/low quality level, or output an overall assessment.

Attribute: {attribute}
Rubric version: {self.rubric_version}
Prompt version: {self.prompt_version}
Evidence contract: {canonical_json(self.rubric.get("input_evidence_contract", {}))}
Attribute context: {canonical_json(self._attribute_context(attribute))}
Atomic criteria: {canonical_json(criteria)}

For every returned evidence_spans item, copy one contiguous span from the title or transcript exactly. If no traceable span supports a criterion, omit that criterion or use an empty evidence_spans list. Analysis may only describe the relation between a returned span and its criterion; do not introduce video facts that are absent from the source.

Return only one JSON object with exactly this schema:
{{
  "attribute": "{attribute}",
  "rubric_version": "{self.rubric_version}",
  "criteria": [
    {{"criterion_id": "one listed ID", "evidence_spans": ["exact source span"], "analysis": "brief evidence relation"}}
  ],
  "summary": "brief source-grounded attribute evidence summary"
}}

Title:
{title}

Transcript:
{transcript}
"""

    def _call(self, attribute: str, title: str, transcript: str, thinking_enabled: bool = True) -> tuple[dict[str, Any], str]:
        if self.client is None:
            raise RuntimeError("DEEPSEEK_API_KEY is required for rubric evidence generation")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": self._prompt(attribute, title, transcript)}],
                response_format={"type": "json_object"},
                max_tokens=4096,
                reasoning_effort="low",
                extra_body={"thinking": {"type": "enabled" if thinking_enabled else "disabled"}},
            )
            message = response.choices[0].message
            content = str(message.content or "")
            payload = parse_json_object(content)
            return payload, content
        except Exception as error:
            raise RuntimeError(f"DeepSeek rubric evidence request failed: {error}") from error

    def _validate(self, payload: dict[str, Any], attribute: str, title: str, transcript: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if set(payload) != {"attribute", "rubric_version", "criteria", "summary"}:
            raise ValueError("Evidence payload keys must be exactly attribute/rubric_version/criteria/summary")
        if str(payload["attribute"]) != attribute or str(payload["rubric_version"]) != self.rubric_version:
            raise ValueError("Evidence attribute or rubric version mismatch")
        if not isinstance(payload["criteria"], list) or not isinstance(payload["summary"], str):
            raise ValueError("Evidence criteria must be a list and summary must be a string")
        text_source = normalize_span(title + "\n" + transcript)
        allowed = {item["criterion_id"] for item in self._criteria(attribute)}
        criteria: list[dict[str, Any]] = []
        input_spans = valid_spans = empty_items = 0
        for item in payload["criteria"]:
            if not isinstance(item, dict) or set(item) != {"criterion_id", "evidence_spans", "analysis"}:
                raise ValueError("Each evidence criterion must contain criterion_id/evidence_spans/analysis")
            criterion_id = str(item["criterion_id"])
            if criterion_id not in allowed:
                raise ValueError(f"Unknown criterion_id {criterion_id} for {attribute}")
            if not isinstance(item["evidence_spans"], list) or not all(isinstance(x, str) for x in item["evidence_spans"]):
                raise ValueError("evidence_spans must be a list of strings")
            if not isinstance(item["analysis"], str):
                raise ValueError("analysis must be a string")
            kept = []
            for span in item["evidence_spans"]:
                input_spans += 1
                if normalize_span(span) and normalize_span(span) in text_source:
                    kept.append(span.strip())
                    valid_spans += 1
            if not kept:
                empty_items += 1
            criteria.append({"criterion_id": criterion_id, "evidence_spans": kept, "analysis": item["analysis"].strip()})
        forbidden = FORBIDDEN_OUTPUT_KEYS & {str(key).lower() for key in payload}
        if forbidden:
            raise ValueError(f"Forbidden evidence fields: {sorted(forbidden)}")
        validated = {"attribute": attribute, "rubric_version": self.rubric_version, "criteria": criteria, "summary": payload["summary"].strip()}
        diagnostics = {
            "input_span_count": input_spans,
            "valid_span_count": valid_spans,
            "evidence_span_valid_ratio": None if input_spans == 0 else valid_spans / input_spans,
            "empty_evidence_item_count": empty_items,
            "criterion_hit_count": int(sum(bool(item["evidence_spans"]) for item in criteria)),
        }
        return validated, diagnostics

    def extract(self, video_id: str, attribute: str, title: str, transcript: str, cache_only: bool = False) -> dict[str, Any]:
        key = self.cache_key(video_id, attribute, title, transcript)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        if cache_only:
            raise KeyError(f"Missing rubric evidence cache entry: {key}")
        last_error: Exception | None = None
        # A valid JSON response can still violate the frozen evidence schema.
        # Retry that transient generation failure rather than weakening schema
        # or traceability requirements.
        for attempt in range(self.max_retries):
            try:
                # Preserve the original thinking-enabled request first. If it
                # cannot produce valid JSON, retry in JSON-only mode rather
                # than repeating the same malformed response pattern.
                payload, raw_content = self._call(
                    attribute,
                    title,
                    transcript,
                    thinking_enabled=not self.json_only_recovery and attempt == 0,
                )
                evidence, diagnostics = self._validate(payload, attribute, title, transcript)
                record = {
                    "cache_key": key, "video_id": str(video_id), "attribute": attribute, "prompt_version": self.prompt_version,
                    "model": self.model, "rubric_version": self.rubric_version, "rubric_sha256": self.rubric_sha256,
                    "title_sha256": sha256_text(title), "transcript_sha256": sha256_text(transcript),
                    "evidence": evidence, "diagnostics": diagnostics, "raw_content": raw_content,
                }
                with self._lock:
                    if key not in self._cache:
                        with self.cache_path.open("a", encoding="utf-8", newline="\n") as stream:
                            stream.write(canonical_json(record) + "\n")
                        self._cache[key] = record
                    return self._cache[key]
            except Exception as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Rubric evidence validation failed after {self.max_retries} attempts: {last_error}")
