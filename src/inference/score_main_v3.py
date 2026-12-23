"""Score science videos with the frozen main_v3-D3 / P2-S2 checkpoint."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import soundfile as sf
import torch

PROJECT = Path(__file__).resolve().parents[2]
BUNDLE = PROJECT / "data" / "inference_bundle"
sys.path.insert(0, str(PROJECT))

from configs.config import CFG
from src.encoders.step_aesthetic_clip import DEFAULT_PROMPTS, SharedCLIPAestheticScorer
from src.encoders.step_audio import AudioEncoder
from src.encoders.step_cover_technical import COVERTechnicalFeatureExtractor
from src.encoders.step_extract import VideoExtractor
from src.encoders.step_llm_knowledge import LLMKnowledgeExtractor
from src.encoders.step_meta import MetaFeatureBuilder
from src.encoders.step_speech_features import compute_speech_features, load_transcript, normalize_speech_features
from src.encoders.step_text import TextEncodeResult, TextEncoder
from src.encoders.step_video import VideoEncoder
from src.encoders.utils_io import get_video_id, load_metadata, load_pt
from src.models.model_mvp import MultiModalQualityModel
from src.training.utils_train import get_device


DEFAULT_CHECKPOINT = BUNDLE / "checkpoints" / "progressive_training" / "P2" / "stage2_best.pt"
DEFAULT_METADATA = Path(CFG.metadata_csv)
DEFAULT_COVER_ROOT = BUNDLE / "models" / "cover" if (BUNDLE / "models" / "cover").exists() else CFG.cover_root
DEFAULT_LLM_CACHE = BUNDLE / "cache" / "llm_knowledge"
FEATURE_DIMS = {
    "text_feat": 768,
    "video_feat": 512,
    "audio_feat": 384,
    "meta_feat": 16,
    "aes_feat": 7,
    "wpm": 1,
    "speech_rhythm_feat": 6,
    "llm_knowledge_feat": 4,
    "llm_reasoning_analysis_feat": 768,
    "cover_technical_feat": 768,
}


def _video_duration(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if fps <= 0 or frames <= 0:
        raise ValueError(f"Cannot determine video duration: {path}")
    return float(frames / fps)


def _vector(sample: dict, key: str, size: int) -> torch.Tensor:
    if key not in sample:
        raise ValueError(f"Required feature missing: {key}")
    value = np.asarray(sample[key], dtype=np.float32).reshape(-1)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Invalid {key}: expected [{size}], got {list(value.shape)}")
    return torch.from_numpy(value).unsqueeze(0)


class MainV3Scorer:
    def __init__(self, checkpoint: Path, metadata_reference: Path, device: str = "cpu",
                 allow_llm_online: bool = False, cover_root: Path | None = None,
                 llm_cache_dir: Path | None = None):
        self.checkpoint = checkpoint.resolve(strict=True)
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        config = payload.get("config", {})
        if (payload.get("experiment"), payload.get("stage")) != ("P2", "stage2"):
            raise ValueError("Expected a P2 stage2 checkpoint")
        required = {"technical_visual_source": "clip_cover", "technical_feature_mode": "full_no_dnsmos",
                    "science_fusion_mode": "concat", "branch_weight_floor": 0.2,
                    "use_cover_features": False, "use_cross_gating": False}
        for key, expected in required.items():
            if config.get(key) != expected:
                raise ValueError(f"Checkpoint {key}: expected {expected!r}, got {config.get(key)!r}")
        self.device = get_device(device)
        self.model = MultiModalQualityModel(**config).to(self.device)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval()
        self.threshold = float(payload["best_threshold"])
        self.checkpoint_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.reference = load_metadata(metadata_reference)
        self.reference_rows = {row["video_id"]: row.to_dict() for _, row in self.reference.iterrows()}
        self.meta_builder = MetaFeatureBuilder(self.reference.category.tolist(), out_dim=16)
        self.allow_llm_online = allow_llm_online
        self.cover_root = cover_root or DEFAULT_COVER_ROOT
        self.feature_reference_dir = (
            BUNDLE / "features" / "main_v3"
            if (BUNDLE / "features" / "main_v3").is_dir()
            else self.checkpoint.parents[2] / "features"
        )
        self.llm_cache_dir = llm_cache_dir or next(
            (path for path in (DEFAULT_LLM_CACHE, Path(CFG.llm_cache_dir))
             if (path / "llm_knowledge_v2.jsonl").is_file()),
            DEFAULT_LLM_CACHE,
        )
        self._extractors = None

    def _release_models(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _metadata(self, row: dict, video_path: Path | None = None) -> dict:
        video_id = get_video_id(video_path) if video_path is not None else str(row.get("video_id", ""))
        value = dict(self.reference_rows.get(video_id, {}))
        value.update({key: item for key, item in row.items() if item is not None and str(item).strip()})
        if video_path is not None:
            if value.get("video_id") and str(value["video_id"]) != video_id:
                raise ValueError(f"Metadata video_id does not match video file: {video_id}")
            value["video_id"] = video_id
            if "duration" not in value or not str(value["duration"]).strip():
                value["duration"] = _video_duration(video_path)
        if not str(value.get("title", "")).strip():
            raise ValueError("title is required to reproduce text and LLM features")
        if not str(value.get("category", "")).strip():
            raise ValueError("category is required for the metadata feature")
        value.setdefault("tags", "")
        value.setdefault("verified", 0)
        value.setdefault("publish_time", "")
        return value

    def _init_extractors(self) -> None:
        if self._extractors is not None:
            return
        missing = [name for name in ("decord", "skvideo", "torchvision", "einops", "timm")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError(f"COVER technical extractor dependencies missing: {', '.join(missing)}")
        local_ffmpeg = BUNDLE / "bin" / "ffmpeg.exe"
        if local_ffmpeg.is_file():
            os.environ["FFMPEG_PATH"] = str(local_ffmpeg)
        elif CFG.ffmpeg_path:
            os.environ["FFMPEG_PATH"] = str(CFG.ffmpeg_path)
        text_model = BUNDLE / "models" / "chinese-robeta-wwm-ext"
        clip_model = BUNDLE / "models" / "openaiclip-vit-large-patch14"
        asr_model = BUNDLE / "models" / "faster-whisper-large-v2"
        text_model = text_model if text_model.is_dir() else Path(CFG.text_model_name)
        clip_model = clip_model if clip_model.is_dir() else Path(CFG.clip_model_name)
        asr_model = asr_model if asr_model.is_dir() else Path(CFG.asr_model_path)
        for name, path in {"text model": text_model, "CLIP model": clip_model,
                           "ASR model": asr_model, "COVER repo": self.cover_root}.items():
            if not Path(path).exists():
                raise FileNotFoundError(f"{name} not found: {path}")
        if not self.allow_llm_online and not (self.llm_cache_dir / "llm_knowledge_v2.jsonl").is_file():
            raise FileNotFoundError(
                f"DeepSeek cache not found: {self.llm_cache_dir}. Pass --llm-cache-dir or "
                "use --llm-online-enroll with DEEPSEEK_API_KEY."
            )
        self.model_paths = {"text": text_model, "clip": clip_model, "asr": asr_model}
        self._extractors = {
            "video": VideoExtractor(audio_sr=CFG.audio_sr),
            "llm": LLMKnowledgeExtractor(api_key=os.environ.get("DEEPSEEK_API_KEY") if self.allow_llm_online else None,
                                         model=CFG.llm_model_name, api_base=CFG.llm_api_base,
                                         cache_dir=self.llm_cache_dir,
                                         cache_policy="prefer" if self.allow_llm_online else "require"),
        }

    def extract(self, video_path: Path, row: dict) -> dict:
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        overrides = any(row.get(key) is not None and str(row[key]).strip()
                        for key in ("title", "tags", "category", "duration", "verified", "publish_time"))
        row = self._metadata(row, video_path)
        video_id = str(row["video_id"])
        meta_feature = None
        reference_path = self.feature_reference_dir / f"{video_id}.pt"
        if not overrides and reference_path.is_file():
            cached = load_pt(reference_path)
            if str(cached.get("video_id", "")) == video_id:
                candidate = np.asarray(cached.get("meta_feat", []), dtype=np.float32)
                if candidate.shape == (16,) and np.isfinite(candidate).all():
                    meta_feature = candidate
        if meta_feature is None:
            meta_feature = self.meta_builder.build(row)
        self._init_extractors()
        ext = self._extractors
        with TemporaryDirectory(prefix="science_score_") as temporary:
            wav = Path(temporary) / "audio.wav"
            frames = Path(temporary) / "frames"
            frames.mkdir()
            ext["video"].extract_audio(video_path, wav)
            ext["video"].extract_frames(video_path, frames, fps=CFG.frame_fps)

            text_encoder = TextEncoder(
                str(self.model_paths["text"]), str(self.model_paths["asr"]), str(self.device), True
            )
            transcript = load_transcript(BUNDLE / "transcripts" / f"{video_id}.json")
            if transcript is None:
                text = text_encoder.encode_fields(str(wav), str(row["title"]), str(row["tags"]))
            else:
                merged = " ".join(part for part in (str(row["title"]), str(row["tags"]),
                                                    transcript.text) if part).strip()
                text = TextEncodeResult(transcript.text, text_encoder.text_embedding(merged),
                                        transcript.segments)
            wpm_raw, rhythm_raw = compute_speech_features(text.segments, sf.info(str(wav)).duration)
            wpm, rhythm = normalize_speech_features(wpm_raw, rhythm_raw)
            science_text = "\n".join(part for part in (str(row["title"]).strip(),
                                                       str(row["tags"]).strip(), text.subtitle) if part)
            llm = ext["llm"].extract_details(science_text)
            if not llm.is_valid:
                raise ValueError("DeepSeek evidence is invalid")
            audio_encoder = AudioEncoder(
                str(self.model_paths["asr"]), str(self.device), out_dim=384,
                shared_model=text_encoder.asr,
            )
            audio_feature = audio_encoder.encode(str(wav)).numpy()
            llm_analysis_feature = text_encoder.text_embedding(
                llm.feature_text(include_reasoning=True)
            ).numpy()
            del audio_encoder, text_encoder
            self._release_models()

            visual = VideoEncoder(str(self.model_paths["clip"]), str(self.device))
            frame_features = visual.encode_frame_features(frames, max_frames=CFG.clip_max_frames)
            video_feature = visual.legacy_project(frame_features.mean(dim=0), output_dim=512)
            del visual
            self._release_models()

            aesthetic_scorer = SharedCLIPAestheticScorer(
                str(self.model_paths["clip"]), prompts=DEFAULT_PROMPTS, device=str(self.device)
            )
            aesthetic = aesthetic_scorer.score_frame_features(frame_features)["dimensions"]
            del aesthetic_scorer, frame_features
            self._release_models()

            cover = COVERTechnicalFeatureExtractor(
                self.cover_root, device=str(self.device), use_amp=self.device.type == "cuda"
            )
            cover_feature = cover.extract(video_path).numpy()
            del cover
            self._release_models()
            return {
                "text_feat": text.embedding.numpy(),
                "video_feat": video_feature.numpy(),
                "audio_feat": audio_feature,
                "aes_feat": np.asarray(list(aesthetic.values()), dtype=np.float32),
                "wpm": np.asarray([wpm], dtype=np.float32),
                "speech_rhythm_feat": rhythm,
                "llm_knowledge_feat": llm.scores,
                "llm_reasoning_analysis_feat": llm_analysis_feature,
                "cover_technical_feat": cover_feature,
                "meta_feat": meta_feature,
            }

    def score(self, features: dict, video_id: str) -> dict:
        inputs = {key: _vector(features, key, size).to(self.device)
                  for key, size in FEATURE_DIMS.items()}
        inputs["llm_analysis_feat"] = inputs.pop("llm_reasoning_analysis_feat")
        # P2-S2 used analysis_scores_concat, which zeroes handcrafted science features.
        inputs["sci_hand_feat"] = torch.zeros((1, 5), device=self.device)
        with torch.inference_mode():
            result = self.model(**inputs)
        scalar = lambda key: float(result[key].item())
        probability = scalar("probability")
        return {
            "video_id": str(video_id), "overall_score": scalar("overall_score"),
            "probability": probability, "threshold": self.threshold,
            "prediction": "top" if probability >= self.threshold else "not_top",
            "scientific_score": float(torch.sigmoid(result["scientific_score"]).item()),
            "technical_score": float(torch.sigmoid(result["technical_score"]).item()),
            "aesthetic_score": float(torch.sigmoid(result["aesthetic_score"]).item()),
            "branch_weights": {name: float(result["branch_weights"][0, i].item())
                               for i, name in enumerate(("scientific", "technical", "aesthetic"))},
            "checkpoint_sha256": self.checkpoint_sha256,
            "model": "main_v3-D3_KEEP_P2_S2_T0", "score_semantics": "ranking_logit_and_top_probability",
        }

    def score_video(self, video_path: Path, row: dict) -> dict:
        return self.score(self.extract(video_path, row), get_video_id(video_path))

    def score_feature_file(self, feature_path: Path, row: dict | None = None) -> dict:
        sample = load_pt(feature_path)
        if sample.get("cover_technical_feature_version") != COVERTechnicalFeatureExtractor.FEATURE_VERSION:
            raise ValueError("Missing or stale COVER technical feature")
        if sample.get("aes_shared_clip_version") != SharedCLIPAestheticScorer.FEATURE_VERSION:
            raise ValueError("Missing or stale shared CLIP aesthetic feature")
        video_id = str(sample.get("video_id", feature_path.stem))
        if row is not None:
            if row.get("video_id") and str(row["video_id"]) != video_id:
                raise ValueError(f"Manifest video_id does not match feature file: {video_id}")
        sample["aes_feat"] = sample["aes_shared_clip_feat"]
        return self.score(sample, video_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--feature-pt", type=Path)
    source.add_argument("--manifest", type=Path, help="CSV with video_path or feature_path, title and category")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--metadata-reference", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--cover-root", type=Path, default=DEFAULT_COVER_ROOT)
    parser.add_argument("--llm-cache-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=CFG.device)
    parser.add_argument("--llm-online-enroll", action="store_true")
    parser.add_argument("--title", default="")
    parser.add_argument("--tags", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--verified", type=int)
    parser.add_argument("--publish-time", default="")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scorer = MainV3Scorer(args.checkpoint, args.metadata_reference, args.device,
                          args.llm_online_enroll, args.cover_root, args.llm_cache_dir)
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        results = []
        for row in rows:
            source_path = row.get("video_path") or row.get("feature_path") or ""
            try:
                if row.get("video_path"):
                    results.append(scorer.score_video(Path(row["video_path"]), row))
                elif row.get("feature_path"):
                    results.append(scorer.score_feature_file(Path(row["feature_path"]), row))
                else:
                    raise ValueError("video_path or feature_path is required")
            except Exception as error:
                results.append({"video_path": source_path, "error": f"{type(error).__name__}: {error}"})
        output = results
    elif args.video:
        row = {"title": args.title, "tags": args.tags, "category": args.category,
               "verified": args.verified, "publish_time": args.publish_time,
               "duration": args.duration}
        output = scorer.score_video(args.video, row)
    else:
        output = scorer.score_feature_file(args.feature_pt)
    rendered = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
