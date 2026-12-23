# Inference Bundle

The ignored `data/inference_bundle/` directory is the local archive for the
`main_v3-D3 / KEEP_P2_S2 / T0` inference route. It contains:

| Path | Source | Purpose |
| --- | --- | --- |
| `models/chinese-robeta-wwm-ext/` | `D:/Projects/science_video_ranker_mvp/` | Text and LLM-analysis encoder |
| `models/openaiclip-vit-large-patch14/` | Same | Shared visual and aesthetic encoder |
| `models/faster-whisper-large-v2/` | Same | ASR and audio embedding |
| `models/cover/` | `D:/Projects/COVER/` | Technical backbone code, config and `COVER.pth` |
| `checkpoints/progressive_training/` | Worktree `1b6b` outputs | P2 stage2 main checkpoint and related stages |
| `checkpoints/legacy_checkpoints/` | Original project outputs | Earlier experimental checkpoints |
| `features/main_v3/` | Worktree `1b6b` outputs | 615 main-model feature files |
| `features/legacy/` | Original project outputs | 653 historical feature files |
| `cache/llm_knowledge/` | Original project cache | DeepSeek v2 JSONL cache |
| `transcripts/` | Original project outputs | ASR transcripts for known videos |
| `metadata/parsed_metadata_filtered.csv` | Original project data | Metadata and category reference |
| `bin/ffmpeg.exe` | Local ffmpeg installation | Audio extraction |

Raw videos and regenerated frame/audio intermediates are not copied because
they exceed available C-drive space. Pass an existing local video path to
`--video`. The main checkpoint and archived feature cache are selected by
default; use `--checkpoint` and `--feature-pt` to select other files.

The worktree's `.venv` is a directory junction to
`F:/Data/science_video_ranker_mvp_env_14f7` because C-drive paging space was
insufficient during raw-video inference. The command path remains
`.\.venv\Scripts\python.exe`. This environment sees system-site packages and
contains `torch 2.9.1+cu128`, `torchvision 0.24.1+cu128`, `decord 0.6.0`,
`scikit-video 1.1.11`, `einops 0.7.0` and `timm 0.9.16`.

The archived main checkpoint, COVER weight and LLM cache have SHA-256 hashes
matching their sources. The RoBERTa, CLIP safetensors and Whisper weight files
also match by SHA-256. The main and legacy feature directories contain 615
and 653 `.pt` files respectively, matching the source counts and byte totals.

From the repository root, score a cached video with:

```powershell
.\.venv\Scripts\python.exe src/inference/score_main_v3.py --feature-pt data/inference_bundle/features/main_v3/7641519671203630363.pt
```

For a new raw video, provide a title and a category. A missing DeepSeek cache
entry requires explicitly enabling `--llm-online-enroll` and setting
`DEEPSEEK_API_KEY` in the environment. Never commit the cache or API key.

The raw-video route was smoke-tested on an existing 8-second MP4 with CUDA:
`overall_score=-1.219803`, `probability=0.227971`, `prediction=not_top`.
The matching archived `.pt` yielded `overall_score=-1.225331` and
`probability=0.227000`. The small difference is expected when extracting
features again, including COVER with AMP. The re-extracted COVER vector had
cosine similarity `0.99999988` and mean absolute difference `4.1e-5` versus
the archived vector. Both scores use threshold `0.65`.
