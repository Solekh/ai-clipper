# AI Clipper

**Predicting YouTube's "Most Replayed" curve from video content, and auto-cutting vertical shorts from its peaks.**
Course project, IUT SOC4040, December 2026.

Upload a long video, and AI Clipper:
1. predicts which moments viewers will re-watch most (the grey "Most Replayed" wave above the YouTube progress bar) **without any view statistics**;
2. picks the top moments (3–10, chosen automatically);
3. renders ready-to-post **9:16 shorts** with face-centred cropping and burned-in subtitles in the video's own language.

---

## Team and contributions

Artificial Intelligence [202602-SOC4040], Inha University in Tashkent, Fall 2026.

| # | Member | Student ID | Contribution |
|---|---|---|---|
| 1 | Adilov Rustam | U2310020 | models, training and comparison |
| 2 | An Artur | U2310033 | feature extraction (sound, speech, chat, face) |
| 3 | Abdurahimov Jahongir | U2310012 | feature extraction (sound, speech, chat, face) |
| 4 | Abdulloyev Soleh | U2310008 | data collection and labels |
| 5 | Axmedova Sevinch | U2310048 | deployment (local application with a user interface) and demo |

Note: roles may change as the project develops. As we work on it, some tasks may turn out bigger or smaller than expected, so we move people between parts where help is needed most.

---

## Results

Main model: **XGBoost regressor on 110 features per 10-second chunk**, evaluated on **379 videos** (124,030 chunks) with 5-fold cross-validation grouped by video, so a test video is never seen in training.

| Metric | **AI Clipper** (379 videos) | MR.HiSum paper, PGL-SUM (31,892 videos) |
|---|---|---|
| mAP@50% | **0.645** | 0.616 |
| mAP@15% | **0.309** | 0.275 |
| F1 (shots + 15% knapsack) | 0.547 | 0.559 |
| Spearman ρ | 0.295 | — |
| Kendall τ | 0.207 | — |

On a dataset about 80× smaller, we match or beat the MR.HiSum (NeurIPS 2023) baseline on mAP. Newer 2025–2026 models are stronger (mAP@15% 0.34–0.42); they use deep video, audio and text embeddings trained on tens of thousands of videos.

**More than 10 model families compared:** linear and logistic regression, Lasso and ElasticNet, LinearSVR, kNN, Random Forest, ExtraTrees, MLP, a small transformer, HistGradientBoosting, XGBoost, LightGBM and CatBoost. Gradient boosting wins (Spearman 0.29–0.30), then RF/ET (0.28–0.29), MLP (0.26–0.28), linear models (≈0.25) and kNN (0.21). We also ran **37 hyperparameter configurations**, with an explanation of each parameter. All of this is in [`report/AI_Clipper_full_report.pdf`](report/AI_Clipper_full_report.pdf).

Same 379 videos, same grouped 5-fold split and same metric (per-video Spearman ρ) for every row:

| # | Approach | Spearman ρ | Selected |
|---|---|---|---|
| 1 | kNN | 0.21 | |
| 2 | Linear models (linear/logistic regression, Lasso, ElasticNet, LinearSVR) | ≈0.25 | |
| 3 | MLP | 0.26–0.28 | |
| 4 | Random Forest / ExtraTrees | 0.28–0.29 | |
| 5 | Gradient boosting (HistGB, LightGBM, CatBoost, **XGBoost**) | 0.29–0.30 | ✔ XGBoost |

Why XGBoost: it is in the top group on every metric, trains in seconds on CPU, and its saved `model.json` loads instantly in the demo, so the site never retrains.

---

## How it works

```
YouTube search (yt-dlp) ─► download video + Most Replayed heatmap + live-chat replay
        │
        ▼
labels: heatmap → 10 s chunks → within-video rank (hrank)
        ignore first/last 2% and SponsorBlock sponsor/intro/outro segments
        │
        ▼
features per 10 s chunk (18 raw signals)
  audio   librosa       loudness, loudness jumps, pitch, silence, sharpness
  speech  faster-whisper words/sec, laughter, exclamations
  faces   MediaPipe     smile, open mouth, surprise, face present, head motion
  visual  OpenCV        motion, scene cuts
  chat    replay        message rate, laughter in chat, has-chat flag
        │
        ▼
context (mr_features.py): within-video z-scores + neighbours ±1/±2 chunks
                          + position + length  →  110 features
        │
        ▼
XGBoost regressor → score per chunk → smoothed → 100-point wave (like YouTube)
        │
        ▼
clipper: peaks ≥20 s apart → ~55 s clips snapped to sentence boundaries
         → 9:16 face crop, 720×1280, Whisper subtitles → MP4 (ffmpeg)
```

### Metrics
- **mAP@50% / mAP@15%**: how well the true top-50% / top-15% points are ranked (MR.HiSum protocol).
- **F1**: shot-based 15% knapsack summary overlap (MR.HiSum protocol). It is inflated: a random wave already scores about 0.48.
- **Spearman ρ / Kendall τ**: per-video rank correlation of the whole curve (0 = random, 1 = perfect).

---

## Repository layout

| Path | Contents |
|---|---|
| `site/` | Web app running on AWS EC2: `app.py` (HTTP server, upload queue, inference), `mr_features.py` (110-feature builder), `train_site_model.py`, peak/moment logic patches, `index.html` (player with wave + shorts). `v2_ui/` is the redesigned front end. |
| `hisum_experiment/` | Experiment on 2,029 MR.HiSum videos with public YouTube-8M features (no downloads): build, train, metrics. |
| `report/` | Full report (PDF/HTML) and the scripts that produced the model comparison and hyperparameter sweeps (`models4.py`, `hp4.py`, `make_report.py`) with raw results (`*.json`, `hp4.log`). |
| `results/benchmark_50/` | First benchmark on 50 videos. |
| `results/v2_165/` | Benchmark on 165 videos (v2 features). |
| `results/hisum_2k/` | MR.HiSum 2K experiment results. |
| `docs/` | Task-1 reports, research notes and comparison write-ups. |

| `pipeline/` | Data collection and feature extraction: `find_links.py` (search videos), `collect.py` (yt-dlp download + Most Replayed heatmap), `labels.py`, `features.py` (sound / speech / chat / face per 1 % piece), `build_dataset.py`, `split.py`, `clip.py` (cut vertical shorts), first model comparison `train_compare.py` with saved models in `pipeline/results/`. `pipeline/automation/` has the batch scripts and systemd units used on EC2. |
| `training/` | Training and benchmark package (`fable/`): dataset join, channel-grouped splits, model zoo (LR, SVM, k-NN, RF, Extra-Trees, XGBoost, LightGBM, MLP, BiGRU), metrics, report. `training/results/benchmark/` holds the benchmark report, tables, plots and the saved XGBoost / LightGBM models; `training/sample_data/` is a small feature + label sample to run it without downloading videos. |

> **Note on data loss.** The full 379-video feature table and the demo's trained `site/model.json` lived on the AWS server and S3 bucket, which were deleted after the project. The code above was recovered from local backups. To rebuild: run `pipeline/` on a URL list → `python -m fable.prepare` in `training/` → `python site/train_site_model.py`.

---

## Running the site

```bash
pip install xgboost pandas numpy scipy librosa soundfile faster-whisper mediapipe opencv-python
# ffmpeg must be on PATH
python site/train_site_model.py [dataset.csv]   # trains site/model.json (default: training/data/dataset.csv)
python site/app.py --port 8090       # then open http://127.0.0.1:8090 and upload a video
```

Inference runs on CPU (Whisper `small`, int8). A 3-clip render takes about 50 s.

---

## Infrastructure

| Component | Role |
|---|---|
| Vast.ai RTX 3090 | downloading, feature extraction (Whisper on GPU), all training experiments |
| AWS S3 | 516 extra videos, full GPU backup (features, models, scripts, results) |
| AWS EC2 | the live site (systemd service, CPU only); model comparison and hyperparameter sweeps |

## Built by us vs reused

| Built by the team | Reused (credited) |
|---|---|
| The dataset: video search and filtering, download scripts, 379 labelled videos (124,030 ten-second chunks) | yt-dlp (downloading), SponsorBlock (sponsor/intro segments) |
| Labels from the Most Replayed heatmap (within-video rank, trimmed edges) | MR.HiSum labels and YouTube-8M features, only for the separate `hisum_experiment/` (CC BY 4.0) |
| Feature extraction pipeline and the 110-feature context builder (`mr_features.py`) | librosa, OpenCV, MediaPipe Face Mesh, faster-whisper (pretrained Whisper `small`) as feature tools |
| Training, model comparison and hyperparameter scripts (`report/models4.py`, `report/hp4.py`) | scikit-learn, XGBoost, LightGBM, CatBoost libraries (models trained by us on our data) |
| Peak picking and clip cutting, the web app and its interface (`site/`) | ffmpeg (video rendering) |

## Data & ethics
- Videos are public YouTube videos with ≥100k views. Raw video files and cookies are **not** in this repository.
- MR.HiSum labels are CC BY 4.0 (Sul et al., NeurIPS 2023).
- No real user data is collected by the site; uploaded files are processed and kept only on the server.

## Limitations & next steps
- 379 labelled videos is small. 516 more are downloaded and waiting for labelling and feature extraction.
- Add CLIP (frames) and CLAP (audio) embeddings for semantic content.
- YouTube links on the site are handled by a separate downloader; private and 18+ videos aren't supported.
