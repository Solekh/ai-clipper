# PROJECT_REPORT — AI Clipper: training pipeline rebuild (AI_FABLE)

*Single-file summary of what was done, the requirements it satisfies, the data, the models and how to run it.*

---

## 1. Project in one paragraph

**Goal.** Given a long YouTube video, predict which 10-second pieces will become the "most replayed" moments so an
automatic clipper can cut Shorts from them. **Supervision** comes from YouTube's own most-replayed heat curve:
in each video the top 10 % of pieces by heat are positives (label 1), the rest negatives. **Inputs** are per-piece
features extracted in `AI-project`: sound (RMS/peaks/spectral), speech (Whisper transcript statistics and keywords),
live-chat velocity (available for ~20 % of videos) and face/visual features (MediaPipe, ~75 % of videos).
**State at hand-over:** 50 labelled videos (batch 1 of a planned 500), 21,650 usable pieces, 2,161 positives
(9.98 %) — but **no real training had ever been run**; the only report was a stale 6-video dry run, the data box
(EC2 t3.large) has no GPU, and the training scripts had several methodological problems.

**Delivered.** A new, self-contained package `AI_FABLE/` that freezes the dataset, builds a leakage-free 80/10/10
split that grows append-only in 100-video batches, runs incremental feature-engineering experiments, trains a zoo of
classical and neural models (GPU-accelerated where it matters), evaluates everything with honest per-video metrics
and confidence intervals, and writes a benchmark report with plots and an explicit "why does the simple model win?"
analysis. The code is validated on synthetic data (7 passing tests); **running it on the real data is the user's
step** (`bash scripts/run_all.sh`), ideally on the self-hosted GPU workstation.

---

## 2. Requirements → what was delivered

| # | Requirement (from the task) | Status | Where |
|---|---|---|---|
| 2 | Label all videos; save labelled dataset; verify 50-video labelling; pipeline that adds features incrementally and tests after each addition; retrain every 100 videos up to 500 | ✅ | `fable/prepare.py` freezes `data/dataset.csv` + `data/videos.csv`; verification in `ANALYSIS.md §2` (per-video positive share 0.095–0.101, 0 duplicates, 0 bad joins); `config.FEATURE_STAGES` S0→S5 with Δ tables in the report; `splits.py` batch column + append-only split; `--batches` flag |
| 3 | Baseline & classical ML (LR, SVM, …) with 80/10/10 split | ✅ | `models.py`: Random, Loudest-rule, Logistic Regression, Linear SVM, RBF SVM, k-NN, Random Forest, Extra-Trees, XGBoost, LightGBM; `splits.make_split` 80/10/10 at **video** level, channel-grouped |
| 4 | Neural networks on GPU + how to get GPU compute | ✅ | `nn.py` TabularMLP + Conv/BiGRU SequenceNet (CUDA, AMP, TF32, early stopping); `device.py`; `scripts/check_gpu.py`; `GPU_SETUP.md` for the **self-hosted workstation** (plus Kaggle/Colab/AWS fallbacks) |
| 5 | Compare all models, benchmark table/report, investigate whether LR/XGBoost beats complex models and why | ✅ | `report.py` → `REPORT.md`, `benchmark_table.csv`, plots; section *"Why do simple models win?"* with paired bootstrap tests, rows-per-parameter, train/test gap, linear-separability share, label noise, imbalance |
| 6 | Proper (not random) metrics, saved with graphs | ✅ | 17 metrics per video, mean + 95 % bootstrap CI, seed std, chat/face subsets, chat-hidden robustness; PNGs in `results/<run>/plots/` |
| 7 | All changes in a new directory `AI_FABLE` | ✅ | Nothing in `AI-project` was modified |
| — | GPU training on self-hosted GPU, not EC2 | ✅ | Code is device-agnostic (`FABLE_DEVICE`), only CSVs need to be copied; see `GPU_SETUP.md §1` |

---

## 3. Audit of the existing training setup and what was changed

| Problem found in `AI-project` | Consequence | Fix in `AI_FABLE` |
|---|---|---|
| Split 40/6/4 with val = 5 videos of one channel; split regenerated from scratch each time | Val metrics measure one creator; test videos can change between runs → not comparable | Append-only, channel-grouped 80/10/10 with chat balancing; new videos only ever join as a new batch |
| Only one hold-out of 4–5 test videos | A single video flips the ranking of models | Headline numbers from channel-grouped 5-fold CV over all 50 videos + 95 % bootstrap CI; fixed split kept as official hold-out |
| Feature normalisation and context window hard-wired | Impossible to see which feature group helps | Stages S0 sound → S1 +text → S2 +chat → S3 +visual → S4 +context ±2 → S5 +temporal, each evaluated with Δ vs previous |
| Threshold fixed at 0.5 / chosen on test | Optimistic F1 | Threshold tuned on **val** by moment-F1, then frozen |
| Hyper-parameters picked on test or not at all | Leakage / weak models | Small per-model grids chosen on val (objective = mean of moment-F1 and PR-AUC), seed 0, reused for other seeds and folds |
| MLP: plain `nn.Sequential`, no early stopping, CPU only | Would overfit 20 k rows, slow | Residual LayerNorm/GELU MLP, AdamW + OneCycle, label smoothing, `pos_weight`, early stopping on val PR-AUC, AMP; GPU |
| No sequence model although the target is temporal | Missed signal | Conv1d + BiGRU over whole videos with random 20-minute crops |
| Metrics pooled over pieces | Long videos dominate | Everything computed per video, then averaged |
| XGBoost with no early stopping, no `scale_pos_weight` | Overfit / poorly calibrated | Early stopping on val, class weight, GPU `hist` |
| Model pickle incompatible with evaluation needs | — | Pickle = model + stage + feature names + threshold + importances; `scripts/predict.py` scores any feature CSV |
| No tests | Regressions invisible | `tests/test_pipeline.py` (synthetic data, 7 tests, ~30 s) |

Full discussion: `ANALYSIS.md`.

---

## 4. Data

| Item | Value |
|---|---|
| Videos | 50 (32 channels), batch 1 of 5 |
| Pieces (10 s) | 21,650 usable |
| Positives | 2,161 (9.98 %), per-video share 0.095–0.101 ✔ (top-10 % rule) |
| Chat available | 10 videos |
| Face features available | 38 videos |
| Feature groups | SOUND (RMS, peaks, spectral …), TEXT (speech rate, keyword flags, sentiment proxies), CHAT (messages/s, emotes, bursts), VISUAL (face count, mouth/eye openness, motion) |
| Derived features | per-video z-score; context ±2 pieces (S4); rolling mean/std over 6 pieces, first difference, relative position and position² (S5) |
| Hidden-signal copies | training rows are duplicated with chat / face columns zeroed so the model also learns to score videos without those signals |
| Split (per batch of 100) | 80 / 10 / 10 videos, channels never straddle splits, chat videos balanced across splits |

**Why "retrain every 100 videos" is now cheap:** `python -m fable.prepare` validates and appends batch *k*;
`bash scripts/run_all.sh` with a new `FABLE_RUN` name reproduces the whole benchmark; `--batches 1` reproduces the
old one; `--learning-curve` shows the metric trend vs number of training videos, so the value of the next 100 videos
is visible before collecting them.

---

## 5. Models

| Model | Family | Hyper-parameters searched on val | GPU |
|---|---|---|---|
| Random scores | baseline | — | – |
| Loudest pieces | rule baseline (RMS rank) | — | – |
| Logistic Regression | linear, balanced | C ∈ {0.03, 0.1, 0.3, 1.0} | – |
| Linear SVM | linear, balanced, Platt-calibrated | C ∈ {0.01, 0.1} | – |
| RBF SVM | kernel (sub-sampled to 8 k rows) | C, γ | – |
| k-NN | instance-based | k ∈ {25, 75} | – |
| Random Forest | bagging | depth, min_leaf | – |
| Extra-Trees | bagging | depth, min_leaf | – |
| XGBoost | gradient boosting, early stopping | depth 3/4/6, lr, subsample | ✔ `device=cuda` |
| LightGBM | gradient boosting (optional, py < 3.14) | leaves, lr | – |
| TabularMLP | residual MLP, AdamW, OneCycle, early stopping | (128×2), (256×3), (512×4) | ✔ AMP bf16/fp16 |
| SequenceNet | Linear → Conv1d → BiGRU, per-video | hidden 64 / 128 | ✔ cuDNN |

All models output a per-piece probability; moments are formed by 3-piece smoothing, thresholding at the
val-tuned threshold and merging runs, exactly as the clipper does.

---

## 6. Evaluation protocol and metrics

* **Protocols:** `fixed` (official 80/10/10 hold-out) and `cv` (channel-grouped 5-fold with an inner val split for
  early stopping / threshold); default `both`. Seeds: 3 (fixed), 1 (cv).
* **Per video, then averaged, then 95 % bootstrap CI over videos:**
  PR-AUC (headline; chance ≈ 0.10), ROC-AUC, F1 / precision / recall / balanced accuracy / MCC at the tuned
  threshold, Brier, Spearman ρ against the raw heat curve, AP@15, P@10 %, **moment precision / recall / F1**,
  number of predicted vs real moments.
* **Robustness slices:** chat-only videos, face-only videos, and "chat hidden" (chat columns zeroed at test time).
* **Statistical comparison:** paired bootstrap of LR and XGBoost against the best neural model (Δ with CI and
  p-value), so a 0.01 difference is not reported as a win.
* **Expected realistic range on 50 videos:** PR-AUC 0.15–0.30, ROC-AUC 0.60–0.72, moment-F1 0.2–0.4. Numbers far
  above this would indicate leakage, not success.

### Why LR / XGBoost are expected to beat the neural nets at this stage (the report tests each point)

1. **Data size:** ~17 k training rows for ≤ 200 inputs; the 512×4 MLP has > 800 k parameters → < 0.02 rows per
   parameter, while LR has ~200. The report prints rows-per-parameter and the train/test PR-AUC gap per model.
2. **Label noise:** the top-10 % cut is a hard threshold on a smooth heat curve; pieces at rank 9–11 % are
   near-identical but labelled differently. Noisy labels favour high-bias models.
3. **Near-linear signal:** loudness, speech bursts and chat spikes are monotone with replay heat; the report
   measures how much of XGBoost's PR-AUC LR already achieves ("linear share").
4. **Imbalance + tiny test sets:** with ~45 positives per test video, variance across videos dwarfs the model
   differences, which the CIs make visible.
5. **When the nets should start winning:** the learning curve (`--learning-curve`) shows whether MLP/GRU slopes are
   steeper than LR's; if so, batches 2–5 are where they overtake.

---

## 7. GPU compute

* **Primary target: self-hosted NVIDIA workstation.** Copy `AI_FABLE/` (or just `data/*.csv` / the
  `features labels meta` folders) from EC2 or S3, install the CUDA PyTorch wheel, run `python scripts/check_gpu.py`,
  then `bash scripts/run_all.sh`. Details in `GPU_SETUP.md`.
* MLP, BiGRU and XGBoost run on the GPU automatically (`FABLE_DEVICE` to override); scikit-learn models stay on CPU
  (seconds each). Memory need < 1 GB; a full run is ~20–40 min on one consumer GPU vs hours on the 2-vCPU EC2.
* Saved models are stored with CPU weights, so inference (`scripts/predict.py`) works on any machine.
* Fallbacks: Kaggle (T4, free), Colab, AWS g4dn/g5.

---

## 8. Deliverables and layout

```
AI_FABLE/
  README.md            how to use (this is the entry point)
  PROJECT_REPORT.md    this document
  ANALYSIS.md          detailed audit of AI-project + rationale for each change
  GPU_SETUP.md         self-hosted GPU workstation setup, data transfer, alternatives
  requirements.txt
  fable/               config, data, splits, features, metrics, device, nn, models, train, prepare, report
  scripts/             check_gpu.py · run_all.sh · predict.py · make_synthetic.py
  tests/               test_pipeline.py (7 tests, synthetic data, all passing)
  data/                (empty until `python -m fable.prepare`)  dataset.csv · videos.csv · split.csv
  results/<run>/       (after training) summary.csv · per_video.csv · benchmark_table.csv · REPORT.md
                       plots/*.png · models/*.pkl · preds__*.json · history__*.json · meta_*.json
```

---

## 9. How to run (user's step)

```bash
# on the GPU workstation (or EC2 for a CPU run)
cd AI_FABLE
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest tests -q                 # sanity, no real data needed
python scripts/check_gpu.py
python -m fable.prepare                   # freeze dataset + 80/10/10 split (append-only)
bash scripts/run_all.sh                   # stage sweep → full zoo → learning curve → REPORT.md
#   or step by step:
python -m fable.train --stages all --models LR XGB MLP
python -m fable.train --stages S4 S5 --models all --seeds 3
python -m fable.train --learning-curve
python -m fable.report
```

Then read `results/benchmark/REPORT.md`: benchmark tables (CV first, fixed second), stage Δ tables, robustness,
*Why do simple models win?*, and the plots.

---

## 10. Verification performed

* `python -m pytest tests -q` → **7 passed** (dataset build + split rules, append-only growth, stage shapes,
  metric sanity, grouped-fold coverage, NN training + pickle round-trip, end-to-end quick train + report).
* `scripts/run_all.sh` syntax-checked and exercised in `--quick` mode on synthetic data; `check_gpu.py` and all
  CLIs run. No command was executed against the real dataset, per instruction.

## 11. Known limitations / next steps

* `AI-project/clip.py` still loads the old pickle format; use `scripts/predict.py` or port its 10 lines of loading.
* 50 videos give wide CIs; the pipeline is built so that conclusions tighten automatically with batches 2–5.
* LightGBM is skipped on Python 3.14 (no wheel); it is included automatically on 3.10–3.12.
* Chat exists for only 10 videos; chat-slice metrics will have very wide CIs until more chat videos are collected.
* Possible future features already easy to plug in as new stages: Whisper text embeddings, audio embeddings
  (e.g. CLAP/VGGish), scene-cut rate, and channel-level priors.
