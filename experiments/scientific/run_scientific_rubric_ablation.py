"""Run the pre-registered R0/R1 Rubric-guided Scientific Branch experiment.

Generation, feature encoding and model training are explicitly separated.  The
R-series never loads visual, audio, technical, aesthetic or overall-model
features.  Historical S0-S3 scripts and caches remain read-only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.encoders.step_rubric_evidence import ATTRIBUTES, DEFAULT_MODEL, PROMPT_VERSION, RubricEvidenceExtractor, sha256_text
from src.encoders.step_rubric_evidence_features import RubricEvidenceFeatureEncoder, cache_sha256, read_complete_evidence, save_video_feature, serialize_evidence
from src.encoders.utils_io import load_metadata, load_pt
from experiments.scientific.run_scientific_s0 import ATTRS, FEATURES, HP, SEEDS, SPLIT_HASH, metrics, sha, table, write_json
from src.training.research.scientific_rubric_branch import CapacityControlFourAdapter, RubricFourAdapter, parameter_count
from experiments.scientific.run_scientific_s1_adapter import FourAttributeAdapters


BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 7012
AUDIT_SEED = 20261007
RUBRIC_FILE = PROJECT / "resources" / "rubrics" / "scientific_rubrics_tcfrta0005_2025_v2.json"
RUBRIC_VERSION = "tcfrta0005_2025_four_attribute_strict_v2"


def now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcript_text(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return str(payload.get("text", "")).strip()


def split_indices(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train, val = train_test_split(np.arange(len(data)), test_size=.2, random_state=42, stratify=data.label)
    inner_train, inner_val = train_test_split(train, test_size=HP["inner_val_ratio"], random_state=HP["inner_split_seed"],
                                              stratify=data.iloc[train].label)
    payload = "\n".join(["train:" + value for value in sorted(data.iloc[train].video_id)] +
                          ["val:" + value for value in sorted(data.iloc[val].video_id)])
    if sha256_text(payload) != SPLIT_HASH or (len(train), len(val), len(inner_train), len(inner_val)) != (492, 123, 393, 99):
        raise ValueError("Fixed split or inner split mismatch")
    return train, val, inner_train, inner_val


def load_inputs(metadata: Path, feature_dir: Path, transcript_dir: Path) -> tuple[pd.DataFrame, list[str], torch.Tensor, torch.Tensor, pd.DataFrame]:
    data = load_metadata(metadata)
    available = {path.stem for path in feature_dir.glob("*.pt")}
    data = data[data.video_id.isin(available)].copy().reset_index(drop=True)
    if len(data) != 615 or data.video_id.nunique() != 615:
        raise ValueError(f"Expected 615 samples, got {len(data)}")
    scores = data[ATTRS].apply(pd.to_numeric, errors="raise")
    if scores.isna().any().any() or not np.isfinite(scores.to_numpy()).all() or not ((scores >= 1) & (scores <= 5)).all().all():
        raise ValueError("Invalid human attribute labels")
    transcripts, values, hashes = [], [], []
    for row in data.itertuples(index=False):
        transcript = transcript_text(transcript_dir / f"{row.video_id}.json")
        sample_path = feature_dir / f"{row.video_id}.pt"
        sample = load_pt(sample_path)
        if str(sample["video_id"]) != row.video_id:
            raise ValueError(f"Feature/video mismatch for {row.video_id}")
        pieces = [np.asarray(sample[key], dtype=np.float32) for key in FEATURES]
        if [piece.shape for piece in pieces] != [(768,), (768,), (4,)] or not np.isfinite(np.concatenate(pieces)).all():
            raise ValueError(f"Invalid R0 source feature for {row.video_id}")
        transcripts.append(transcript)
        values.append(np.concatenate(pieces))
        hashes.append({"video_id": row.video_id, "feature_path": str(sample_path.resolve()), "sha256": sha(sample_path),
                       "title_sha256": sha256_text(str(row.title or "")), "transcript_sha256": sha256_text(transcript)})
    return data, transcripts, torch.from_numpy(np.stack(values)), torch.from_numpy(scores.to_numpy(dtype=np.float32) / 5.0), pd.DataFrame(hashes)


def load_r0_predictions(s1_dir: Path, data: pd.DataFrame, val: np.ndarray, target: np.ndarray) -> dict[int, np.ndarray]:
    source = pd.read_csv(s1_dir / "predictions_by_model_seed.csv", dtype={"video_id": str})
    output: dict[int, np.ndarray] = {}
    expected_ids = data.iloc[val].video_id.tolist()
    for seed in SEEDS:
        frame = source[(source.model == "adapter") & (source.seed == seed)].copy().set_index("video_id").reindex(expected_ids)
        if frame.isna().any().any() or len(frame) != 123:
            raise ValueError(f"S1 R0 prediction source is incomplete for seed {seed}")
        prediction = np.stack([frame[f"pred_{attribute}"].to_numpy(dtype=np.float32) for attribute in ATTRS], axis=1)
        truth = np.stack([frame[f"true_{attribute}"].to_numpy(dtype=np.float32) for attribute in ATTRS], axis=1)
        if not np.allclose(truth, target, atol=1e-7, rtol=0):
            raise ValueError("S1 R0 targets do not match the fixed validation target")
        output[seed] = prediction
    return output


def preflight(out: Path, metadata: Path, feature_dir: Path, transcript_dir: Path, s1_dir: Path, rubric_file: Path, data: pd.DataFrame,
              transcripts: list[str], base: torch.Tensor, target: torch.Tensor, hashes: pd.DataFrame) -> dict[str, Any]:
    train, val, inner_train, inner_val = split_indices(data)
    s1_config = json.loads((s1_dir / "config.json").read_text(encoding="utf-8"))
    if s1_config["split_hash"] != SPLIT_HASH or s1_config["features"] != FEATURES or s1_config["hyperparameters"] != HP:
        raise ValueError("S1 configuration does not match fixed R-series protocol")
    s1_manifest = pd.read_csv(s1_dir / "split_manifest.csv", dtype={"video_id": str}) if (s1_dir / "split_manifest.csv").exists() else pd.read_csv(PROJECT / "outputs" / "scientific_s0" / "split_manifest.csv", dtype={"video_id": str})
    if set(s1_manifest.loc[s1_manifest.split == "validation", "video_id"]) != set(data.iloc[val].video_id):
        raise ValueError("S1 and R-series validation membership mismatch")
    rubric = json.loads(rubric_file.read_text(encoding="utf-8"))
    rubric_hash = digest_file(rubric_file)
    if tuple(ATTRIBUTES) != tuple(ATTRS) or rubric["rubric_version"] != RUBRIC_VERSION:
        raise ValueError("Rubric attribute/version mismatch")
    r0, r1, r0c = parameter_count(FourAttributeAdapters()), parameter_count(RubricFourAdapter()), parameter_count(CapacityControlFourAdapter())
    if abs(r0c - r1) / r1 >= .05:
        raise ValueError("R0C is not within 5% of R1 parameters")
    manifest = data[["video_id", "label", *ATTRS, "sci_target"]].copy()
    manifest["split"] = "train"
    manifest.loc[val, "split"] = "validation"
    manifest["inner_split"] = "not_selected"
    manifest.loc[inner_train, "inner_split"] = "inner_train"
    manifest.loc[inner_val, "inner_split"] = "inner_validation"
    manifest.to_csv(out / "split_manifest.csv", index=False, encoding="utf-8-sig")
    hashes.to_csv(out / "source_feature_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"video_id": data.video_id, "title": data.title.fillna(""), "transcript_sha256": [sha256_text(x) for x in transcripts],
                  "transcript_is_empty": [not bool(x) for x in transcripts]}).to_csv(out / "generation_input_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([
        {"model": "R0", "parameters": r0, "relative_to_r1": r0 / r1},
        {"model": "R1", "parameters": r1, "relative_to_r1": 1.0},
        {"model": "R0C", "parameters": r0c, "relative_to_r1": r0c / r1},
        {"model": "R1W", "parameters": r1, "relative_to_r1": 1.0},
    ]).to_csv(out / "parameter_comparison.csv", index=False, encoding="utf-8-sig")
    protected = {str(path.resolve()): digest_file(path) for path in [metadata, rubric_file, s1_dir / "config.json", s1_dir / "predictions_by_model_seed.csv"]}
    write_json(out / "rubric_manifest.json", {"path": str(rubric_file.resolve()), "sha256": rubric_hash, "rubric_version": rubric["rubric_version"],
               "source_standard": rubric["source_standard"], "attribute_note": rubric["attribute_note"]})
    config = {"experiment": "Rubric-guided Scientific Branch R-series", "created_at": now(), "samples": 615, "split_hash": SPLIT_HASH,
              "seeds": SEEDS, "metadata": str(metadata.resolve()), "feature_dir": str(feature_dir.resolve()), "transcript_dir": str(transcript_dir.resolve()),
              "s1_dir": str(s1_dir.resolve()), "rubric_path": str(rubric_file.resolve()), "rubric_sha256": rubric_hash,
              "prompt_version": rubric.get("prompt_version", PROMPT_VERSION), "base_features": FEATURES, "base_input_dim": int(base.shape[1]), "evidence_dim": 768,
              "hyperparameters": HP, "selection": "fixed 393/99 inner MSE selection, reset then refit all 492; 123 validation final only",
              "training_api_requests": 0, "wrong_rubric_permutation": {"science_info": "science_access", "topic_importance": "content_interest", "science_access": "science_info", "content_interest": "topic_importance"},
              "protected_source_hashes": protected, "script_sha256": sha(__file__)}
    write_json(out / "experiment_manifest.json", config)
    write_json(out / "preflight_integrity.json", {"passed": True, "base_shape": list(base.shape), "target_shape": list(target.shape),
               "split": {"train": len(train), "validation": len(val), "inner_train": len(inner_train), "inner_validation": len(inner_val)},
               "split_hash": SPLIT_HASH, "rubric_sha256": rubric_hash, "empty_transcript_count": int(sum(not value for value in transcripts)),
               "r0c_relative_parameter_delta": abs(r0c - r1) / r1, "source_feature_count": len(hashes)})
    return {"train": train, "val": val, "inner_train": inner_train, "inner_val": inner_val, "rubric": rubric, "rubric_hash": rubric_hash, "protected": protected}


def generate_evidence(data: pd.DataFrame, transcripts: list[str], extractor: RubricEvidenceExtractor, workers: int) -> None:
    tasks = [(str(row.video_id), attribute, str(row.title or ""), transcript) for (_, row), transcript in zip(data.iterrows(), transcripts) for attribute in ATTRIBUTES]
    errors: list[str] = []
    def task(value: tuple[str, str, str, str]) -> None:
        video_id, attribute, title, transcript = value
        extractor.extract(video_id, attribute, title, transcript)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task, value): value[:2] for value in tasks}
        for position, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                future.result()
            except Exception as error:
                video_id, attribute = futures[future]
                errors.append(f"{video_id}/{attribute}: {type(error).__name__}: {error}")
                print(f"Rubric evidence failure {errors[-1]}", flush=True)
            if position == 1 or position % 50 == 0 or position == len(tasks):
                print(f"Rubric evidence {position}/{len(tasks)} failures={len(errors)}", flush=True)
    if errors:
        raise RuntimeError("Rubric cache incomplete; no training will run.\n" + "\n".join(errors[:20]))


def encode_features(out: Path, feature_out: Path, data: pd.DataFrame, records: dict[str, dict[str, dict[str, Any]]],
                    rubric_hash: str, text_model: Path, evidence_cache_hash: str, prompt_version: str) -> None:
    if feature_out.exists():
        if any(feature_out.iterdir()):
            raise FileExistsError("Rubric feature directory already contains artifacts")
    else:
        feature_out.mkdir(parents=True)
    encoder = RubricEvidenceFeatureEncoder(text_model)
    serializations = {attribute: [serialize_evidence(records[str(video_id)][attribute]) for video_id in data.video_id] for attribute in ATTRIBUTES}
    matrices = {attribute: encoder.encode_many(serializations[attribute]) for attribute in ATTRIBUTES}
    for index, video_id in enumerate(data.video_id):
        save_video_feature(feature_out / f"{video_id}.pt", str(video_id), {attribute: matrices[attribute][index] for attribute in ATTRIBUTES},
                           records[str(video_id)][ATTRIBUTES[0]]["rubric_version"], evidence_cache_hash, text_model, prompt_version)
    feature_hashes = [{"video_id": path.stem, "sha256": sha(path)} for path in sorted(feature_out.glob("*.pt"))]
    if len(feature_hashes) != 615:
        raise ValueError("Expected 615 rubric feature files")
    pd.DataFrame(feature_hashes).to_csv(out / "rubric_evidence_feature_manifest.csv", index=False, encoding="utf-8-sig")
    write_json(out / "rubric_evidence_feature_hash.json", {"feature_dir": str(feature_out.resolve()), "manifest_sha256": sha(out / "rubric_evidence_feature_manifest.csv"),
               "evidence_cache_sha256": evidence_cache_hash, "rubric_sha256": rubric_hash, "encoder": str(text_model.resolve()), "feature_version": "rubric-evidence-roberta-cls-v1", "count": 615})


def load_evidence_features(data: pd.DataFrame, feature_out: Path, evidence_cache_hash: str) -> torch.Tensor:
    values = []
    for video_id in data.video_id:
        payload = torch.load(feature_out / f"{video_id}.pt", map_location="cpu", weights_only=False)
        if str(payload["video_id"]) != str(video_id) or payload["evidence_cache_sha256"] != evidence_cache_hash:
            raise ValueError(f"Invalid rubric feature payload {video_id}")
        matrix = np.stack([np.asarray(payload[f"rubric_evidence_{attribute}_feat"], dtype=np.float32) for attribute in ATTRIBUTES])
        if matrix.shape != (4, 768) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid evidence feature matrix {video_id}")
        values.append(matrix)
    return torch.from_numpy(np.stack(values))


def model_for(kind: str, seed: int) -> nn.Module:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if kind == "r1": return RubricFourAdapter()
    if kind == "r1w": return RubricFourAdapter(wrong_rubric=True)
    if kind == "r0c": return CapacityControlFourAdapter()
    raise ValueError(kind)


def train(kind: str, base: torch.Tensor, evidence: torch.Tensor, target: torch.Tensor, indexes: np.ndarray, seed: int,
          epochs: int, monitor: np.ndarray | None) -> tuple[nn.Module, int, list[dict[str, Any]]]:
    model = model_for(kind, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    loader = DataLoader(TensorDataset(base[indexes], evidence[indexes], target[indexes]), batch_size=HP["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(1, HP["max_epochs"] + 1):
        model.train(); total = 0.0
        for x_base, x_evidence, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x_base, x_evidence), y)
            if not torch.isfinite(loss): raise ValueError("Nonfinite rubric loss")
            loss.backward(); optimizer.step(); total += float(loss.item()) * len(y)
        item: dict[str, Any] = {"model": kind, "seed": seed, "phase": "selection" if monitor is not None else "refit", "epoch": epoch, "train_mse": total / len(indexes)}
        if monitor is not None:
            model.eval()
            with torch.inference_mode(): value = float(nn.functional.mse_loss(model(base[monitor], evidence[monitor]), target[monitor]).item())
            item["inner_val_mse"] = value
            if value < best: best, best_epoch, stale = value, epoch, 0
            else: stale += 1
        history.append(item)
        if epoch == 1 or epoch % 10 == 0: print(f"{kind} seed={seed} {item['phase']} epoch={epoch} mse={item['train_mse']:.6f}", flush=True)
        if monitor is not None and stale >= HP["patience"]: break
    return model, best_epoch if monitor is not None else epochs, history


def aggregate(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    p, y = prediction.mean(axis=1), target.mean(axis=1)
    return {"srcc": float(spearmanr(p, y).statistic), "plcc": float(pearsonr(p, y).statistic), "mae": float(np.abs(p-y).mean()), "mse": float(np.square(p-y).mean())}


def bootstrap(predictions: dict[str, dict[int, np.ndarray]], target: np.ndarray, comparison: tuple[str, str]) -> dict[str, Any]:
    candidate, baseline = comparison; rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {"macro_srcc": [], "aggregate_srcc": []}
    for _ in range(BOOTSTRAP_SAMPLES):
        indices = rng.integers(0, len(target), size=len(target))
        for name, fn in (("macro_srcc", lambda value: metrics(value, target[indices])["Macro"]["srcc"]), ("aggregate_srcc", lambda value: aggregate(value, target[indices])["srcc"])):
            result[name].append(float(np.mean([fn(predictions[candidate][seed][indices]) - fn(predictions[baseline][seed][indices]) for seed in SEEDS])))
    return {"comparison": f"{candidate} - {baseline}", "repetitions": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
            "results": {name: {"mean": float(np.mean(values)), "ci95_percentile": [float(np.quantile(values, .025)), float(np.quantile(values, .975))], "positive_fraction": float(np.mean(np.asarray(values) > 0))} for name, values in result.items()}}


def quality_audit(out: Path, data: pd.DataFrame, records: dict[str, dict[str, dict[str, Any]]]) -> None:
    rng = np.random.default_rng(AUDIT_SEED); selected = rng.choice(data.index.to_numpy(), size=30, replace=False); rows = []
    for index in selected:
        video_id = str(data.loc[index, "video_id"])
        for attribute in ATTRIBUTES:
            for criterion in records[video_id][attribute]["evidence"]["criteria"]:
                for span in criterion["evidence_spans"] or [""]:
                    rows.append({"video_id": video_id, "attribute": attribute, "criterion_id": criterion["criterion_id"], "evidence_span": span,
                                 "span_traceable": "auto_true" if span else "empty", "criterion_relevant": "pending_manual", "unsupported_expansion": "pending_manual", "notes": ""})
    pd.DataFrame(rows).to_csv(out / "evidence_quality_audit_sample.csv", index=False, encoding="utf-8-sig")
    all_records = [record for per_video in records.values() for record in per_video.values()]
    input_count = sum(record["diagnostics"]["input_span_count"] for record in all_records); valid_count = sum(record["diagnostics"]["valid_span_count"] for record in all_records)
    empty = sum(record["diagnostics"]["criterion_hit_count"] == 0 for record in all_records)
    write_json(out / "evidence_quality_audit_summary.json", {"audit_seed": AUDIT_SEED, "sampled_videos": 30, "records": len(all_records),
               "span_traceability_rate": None if input_count == 0 else valid_count / input_count, "empty_evidence_ratio": empty / len(all_records),
               "criterion_relevance_rate": "pending_manual", "unsupported_expansion_rate": "pending_manual"})


def train_and_summarize(out: Path, data: pd.DataFrame, base: torch.Tensor, target: torch.Tensor, evidence: torch.Tensor,
                        protocol: dict[str, Any], r0_predictions: dict[int, np.ndarray], cache_hash: str, feature_hash: str) -> None:
    predictions: dict[str, dict[int, np.ndarray]] = {"r0": r0_predictions, "r1": {}}
    history, epochs = [], []
    for seed in SEEDS:
        _, selected, selection_history = train("r1", base, evidence, target, protocol["inner_train"], seed, HP["max_epochs"], protocol["inner_val"])
        model, _, refit_history = train("r1", base, evidence, target, protocol["train"], seed, selected, None)
        model.eval()
        with torch.inference_mode(): predictions["r1"][seed] = model(base[protocol["val"]], evidence[protocol["val"]]).numpy()
        history.extend(selection_history + refit_history); epochs.append({"model": "r1", "seed": seed, "selected_epoch": selected})
        torch.save({"model_state_dict": model.state_dict(), "model": "r1", "seed": seed, "selected_epoch": selected, "split_hash": SPLIT_HASH,
                    "evidence_cache_sha256": cache_hash, "evidence_feature_sha256": feature_hash}, out / "checkpoints" / f"r1_seed_{seed}.pt")
    target_val = target[protocol["val"]].numpy()
    r0_values = [metrics(predictions["r0"][seed], target_val)["Macro"]["srcc"] for seed in SEEDS]
    r1_values = [metrics(predictions["r1"][seed], target_val)["Macro"]["srcc"] for seed in SEEDS]
    trigger = float(np.mean(r1_values)) > float(np.mean(r0_values)) and sum(a > b for a, b in zip(r1_values, r0_values)) >= 2
    if trigger:
        for kind in ("r0c", "r1w"):
            predictions[kind] = {}
            for seed in SEEDS:
                _, selected, selected_history = train(kind, base, evidence, target, protocol["inner_train"], seed, HP["max_epochs"], protocol["inner_val"])
                model, _, refit_history = train(kind, base, evidence, target, protocol["train"], seed, selected, None)
                model.eval()
                with torch.inference_mode(): predictions[kind][seed] = model(base[protocol["val"]], evidence[protocol["val"]]).numpy()
                history.extend(selected_history + refit_history); epochs.append({"model": kind, "seed": seed, "selected_epoch": selected})
                torch.save({"model_state_dict": model.state_dict(), "model": kind, "seed": seed, "selected_epoch": selected, "split_hash": SPLIT_HASH,
                            "evidence_cache_sha256": cache_hash, "evidence_feature_sha256": feature_hash}, out / "checkpoints" / f"{kind}_seed_{seed}.pt")
    rows, paired_rows = [], []
    for kind, per_seed in predictions.items():
        for seed, prediction in per_seed.items():
            result = metrics(prediction, target_val)
            rows.extend({"model": kind, "seed": seed, "attribute": attr, **values} for attr, values in result.items())
            for position, video_id in enumerate(data.iloc[protocol["val"]].video_id):
                paired_rows.append({"video_id": video_id, "seed": seed, "model": kind,
                                    **{f"true_{attr}": float(target_val[position, index]) for index, attr in enumerate(ATTRS)},
                                    **{f"pred_{attr}": float(prediction[position, index]) for index, attr in enumerate(ATTRS)}})
    metrics_frame = pd.DataFrame(rows); metrics_frame.to_csv(out / "metrics_all_seeds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_rows).to_csv(out / "paired_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False, encoding="utf-8-sig"); pd.DataFrame(epochs).to_csv(out / "selected_epochs.csv", index=False, encoding="utf-8-sig")
    summary = metrics_frame.groupby(["model", "attribute"])[["srcc", "plcc", "mae", "mse"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["model", "attribute"] + [f"{metric}_{stat}" for metric, stat in summary.columns[2:]]
    summary.to_csv(out / "attribute_metrics_summary.csv", index=False, encoding="utf-8-sig")
    aggregate_rows = []
    for kind, per_seed in predictions.items():
        for seed, prediction in per_seed.items(): aggregate_rows.append({"model": kind, "seed": seed, **aggregate(prediction, target_val)})
    aggregate_frame = pd.DataFrame(aggregate_rows); aggregate_frame.to_csv(out / "scientific_aggregate_all_seeds.csv", index=False, encoding="utf-8-sig")
    aggregate_summary = aggregate_frame.groupby("model")[["srcc", "plcc", "mae", "mse"]].agg(["mean", "std"]).reset_index()
    aggregate_summary.columns = ["model"] + [f"{metric}_{stat}" for metric, stat in aggregate_summary.columns[1:]]
    aggregate_summary.to_csv(out / "scientific_aggregate_summary.csv", index=False, encoding="utf-8-sig")
    per_seed = pd.DataFrame({"seed": SEEDS, "r0_macro_srcc": r0_values, "r1_macro_srcc": r1_values})
    per_seed["r1_minus_r0"] = per_seed.r1_macro_srcc - per_seed.r0_macro_srcc; per_seed.to_csv(out / "per_seed_comparison.csv", index=False, encoding="utf-8-sig")
    comparisons = [("r1", "r0")]
    if trigger: comparisons.extend([("r1", "r0c"), ("r1", "r1w")])
    bootstraps = {}
    for candidate, baseline in comparisons:
        result = bootstrap(predictions, target_val, (candidate, baseline)); bootstraps[f"{candidate}_minus_{baseline}"] = result
        write_json(out / f"bootstrap_{candidate}_minus_{baseline}.json", result)
    source_unchanged = all(digest_file(Path(path)) == expected for path, expected in protocol["protected"].items())
    if not source_unchanged: raise RuntimeError("Frozen source changed during R-series experiment")
    r1_boot = bootstraps["r1_minus_r0"]["results"]["macro_srcc"]
    if not trigger: case, recommendation = "D", "Do not run R2/R3 or S3-R; keep the current Four-Adapter Scientific Branch."
    elif r1_boot["ci95_percentile"][0] > 0 and all(bootstraps[key]["results"]["macro_srcc"]["mean"] > 0 for key in bootstraps if key != "r1_minus_r0"):
        case, recommendation = "A", "Proceed to the pre-registered R2/R3 evidence-component ablations before considering S3-R."
    else: case, recommendation = "C", "Evidence is promising but controls/bootstrap are not decisive; do not enter S3-R yet."
    report = ["# Rubric-guided Scientific Branch Experiment", "", "## Research Questions", "", "RQ1 tests R1-R0; RQ2 uses the capacity and wrong-rubric controls when triggered. RQ3/RQ4 are not run in this first round.",
              "", "## Model Parameters", "", table(pd.read_csv(out / "parameter_comparison.csv")), "", "## Attribute Metrics", "", table(summary), "", "## Scientific Aggregate", "", table(aggregate_summary),
              "", "## Bootstrap", "", "```json", json.dumps(bootstraps, ensure_ascii=False, indent=2, allow_nan=False), "```", "", "## Decision", "", f"Case `{case}`. {recommendation}",
              "", "## Limits", "", "The fixed 123-video validation split has been used in prior experiments. The 30-video evidence audit records automatic traceability; criterion relevance and unsupported-expansion columns require human review and were not used for training or selection."]
    (out / "RUBRIC_EXPERIMENT_SUMMARY.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    rubric_path = protocol["protected"].keys()
    frozen_rubric = next(path for path in rubric_path if path.endswith(".json") and "rubrics" in path)
    implementation = ["# Implementation and Experiment Report", "", "## Added Files", "", f"- `{frozen_rubric}`: frozen atomic operational rubric.", "- `pipeline/step_rubric_evidence.py`: DeepSeek evidence generation, cache and source-span validation.", "- `pipeline/step_rubric_evidence_features.py`: local RoBERTa 4x768D feature cache.", "- `training/research/scientific_rubric_branch.py`: R1/R1W/R0C only.", "- `experiments/scientific/run_scientific_rubric_ablation.py`: isolated protocol runner.", "", "## Cache and Isolation", "", f"Evidence cache SHA256: `{cache_hash}`. Feature manifest SHA256: `{feature_hash}`. Training API requests: 0. R0 is a read-only S1 prediction reference; R1/R0C/R1W use only Scientific Branch inputs.", "", "## Decision", "", f"Case `{case}`. {recommendation}"]
    (out / "IMPLEMENTATION_AND_EXPERIMENT_REPORT.md").write_text("\n".join(implementation) + "\n", encoding="utf-8")
    write_json(out / "completion.json", {"status": "completed", "case": case, "control_triggered": trigger, "next_step": recommendation,
               "training_api_requests": 0, "cache_sha256": cache_hash, "feature_manifest_sha256": feature_hash, "source_integrity": source_unchanged})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True); parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--transcript-dir", type=Path, required=True); parser.add_argument("--text-model", type=Path, required=True)
    parser.add_argument("--s1-dir", type=Path, default=PROJECT / "outputs" / "scientific_s1_adapter")
    parser.add_argument("--rubric", type=Path, default=RUBRIC_FILE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs" / "scientific_rubric_evidence_v2")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "cache" / "rubric_evidence")
    parser.add_argument("--feature-output-dir", type=Path, default=PROJECT / "outputs" / "rubric_evidence_features_v2")
    parser.add_argument("--api-key", default=os.environ.get("DEEPSEEK_API_KEY", "")); parser.add_argument("--api-model", default=DEFAULT_MODEL)
    parser.add_argument("--request-timeout", type=float, default=120.0); parser.add_argument("--request-retries", type=int, default=3)
    parser.add_argument("--json-only-recovery", action="store_true", help="Disable thinking only for targeted recovery retries.")
    parser.add_argument("--workers", type=int, default=3); parser.add_argument("--phase", choices=("preflight", "generate", "encode", "train", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); out = args.output_dir.resolve()
    allowed = {"checkpoints", "split_manifest.csv", "source_feature_manifest.csv", "generation_input_manifest.csv", "parameter_comparison.csv", "rubric_manifest.json", "experiment_manifest.json", "preflight_integrity.json"}
    allowed_logs = {"generation.log", "generation.err.log", "generation_v2.log", "generation_v2.err.log"}
    if out.exists():
        if any(out.iterdir()):
            if not args.resume or not {path.name for path in out.iterdir()}.issubset(allowed | allowed_logs | {"rubric_evidence_cache_hash.json", "evidence_quality_audit_sample.csv", "evidence_quality_audit_summary.json", "rubric_evidence_feature_hash.json", "rubric_evidence_feature_manifest.csv"}) or any((out / "checkpoints").glob("*.pt")):
                raise FileExistsError("Refusing to overwrite a frozen or completed rubric experiment")
        else:
            (out / "checkpoints").mkdir()
    else:
        out.mkdir(parents=True, exist_ok=False); (out / "checkpoints").mkdir()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    data, transcripts, base, target, hashes = load_inputs(args.metadata, args.feature_dir, args.transcript_dir)
    rubric_file = args.rubric.resolve()
    protocol = preflight(out, args.metadata, args.feature_dir, args.transcript_dir, args.s1_dir, rubric_file, data, transcripts, base, target, hashes)
    if args.phase == "preflight": print(f"Preflight complete: {out}"); return
    if not args.api_key: raise RuntimeError("DEEPSEEK_API_KEY is required; dummy evidence is forbidden")
    extractor = RubricEvidenceExtractor(rubric_file, args.cache_dir, args.api_key, args.api_model,
                                        max_retries=args.request_retries, request_timeout=args.request_timeout,
                                        json_only_recovery=args.json_only_recovery)
    generate_evidence(data, transcripts, extractor, args.workers)
    evidence_hash = cache_sha256(extractor.cache_path)
    write_json(out / "rubric_evidence_cache_hash.json", {"path": str(extractor.cache_path.resolve()), "sha256": evidence_hash, "records": 615 * 4,
               "rubric_sha256": protocol["rubric_hash"], "prompt_version": extractor.prompt_version, "model": args.api_model})
    records = read_complete_evidence(extractor.cache_path, data.video_id.astype(str).tolist(), protocol["rubric_hash"], extractor.prompt_version)
    quality_audit(out, data, records)
    if args.phase == "generate": print(f"Evidence generation complete: {extractor.cache_path}"); return
    encode_features(out, args.feature_output_dir.resolve(), data, records, protocol["rubric_hash"], args.text_model, evidence_hash, extractor.prompt_version)
    feature_hash = sha(out / "rubric_evidence_feature_manifest.csv")
    if args.phase == "encode": print(f"Evidence feature encoding complete: {args.feature_output_dir}"); return
    evidence = load_evidence_features(data, args.feature_output_dir.resolve(), evidence_hash)
    r0 = load_r0_predictions(args.s1_dir, data, protocol["val"], target[protocol["val"]].numpy())
    train_and_summarize(out, data, base, target, evidence, protocol, r0, evidence_hash, feature_hash)
    print(f"Rubric R-series complete: {out}")


if __name__ == "__main__":
    main()
