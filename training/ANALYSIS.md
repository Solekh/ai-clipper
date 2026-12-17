# ANALYSIS — current training environment of AI-project and what AI_FABLE changes

Review date: 2026-12-03. Source: `/home/ubuntu/AI-project` (code, `README.md`, `SESSION_HANDOFF.md`, `data/`).

## 1. Where the project is

| Stage | Status | Evidence |
|---|---|---|
| Collection | **stalled** at 50 downloaded videos (116 metadata, 103 label files); YouTube returns HTTP 403 for downloads from EC2 | `SESSION_HANDOFF.md`, `data/collection_log.csv` |
| Labelling | **done and correct** for all 50 videos with features | see §2 |
| Features | 50 feature CSVs (18 raw columns each), transcripts cached | `data/features/` |
| Split | `data/split.csv` exists: 40 / 6 / 4 videos — **not 80/10/10** and the validation set is 5 videos from *one* channel | `data/split.csv` |
| Training | **never run on the real data**. `results/report.md` is from a 6-video dry run (3 train / 1 val / 2 test) | `results/report.md` header |
| GPU | none on this EC2 (`m7i-flex.large`, 2 vCPU, 7.6 GiB); `torch 2.15.0+cpu` | `nvidia-smi` missing, `torch.cuda.is_available() == False` |

## 2. Label check (the "50 videos labelled" claim)

Verified from `data/pretraining_dataset.csv` / the label CSVs:

* 50 videos, 21,650 usable pieces, 2,161 positives = **9.98 %**; per-video positive share is 0.095–0.101 → the
  "top 10 % most replayed per video" rule is applied exactly, 1,696 intro/outro/sponsor pieces are `-1`.
* Feature and label files align by piece index; at most one trailing piece differs in length (handled).
* 10 videos have chat, 38 videos show a face in ≥ 20 % of pieces, 32 distinct channels, length 10–117 min.
* All feature values are finite; counts are non-negative.

**Verdict: labelling matches the plan and is ready.** `python -m fable.prepare` re-validates this every time and
warns if a video deviates from the 10 % rule.

The plan "train after every 100 videos (500 total)" is supported by an **append-only split with batch numbers**:
new videos are placed in the next batch and never move an existing video between train / val / test, so later
benchmarks are comparable and the test set can never leak into training. `--batches 1 2` trains on the first two
batches; `learning_curve.csv` shows how metrics scale with the number of training videos so the value of the next
100 videos can be predicted.

## 3. Problems found in the existing training code (`train_compare.py`, `mlp.py`, `split.py`)

| # | Problem | Consequence | AI_FABLE fix |
|---|---|---|---|
| 1 | Split is 70/15/15 by default, actual file 40/6/4; val = 5 videos of one channel | hyper-parameters & thresholds tuned on one streamer's style; requested 80/10/10 not met | `fable.splits.make_split`: 80/10/10, channel-grouped, chat-balanced, append-only; `--reset-split` only if explicitly asked |
| 2 | Only 4–5 test videos | test moment-F1 moves by ±0.2 depending on which videos land in test → "random-looking" numbers | channel-grouped **5-fold CV over all 50 videos** (every video is tested once) + 95 % bootstrap CIs over videos; fixed split kept as the official hold-out |
| 3 | Only moment F1 / AP@15 reported; no ROC-AUC, PR-AUC, MCC, Brier, no chance levels | impossible to tell 0.37 F1 from noise | full per-video metric set with chance levels, paired bootstrap deltas between models |
| 4 | No SVM; LR grid of 2 values; MLP = 2 small configs, 80 epochs, CPU | requested model set incomplete, networks under-tuned | LR, Linear SVM, RBF SVM, k-NN, RF, Extra-Trees, XGBoost, (LightGBM), residual MLP, BiGRU sequence net |
| 5 | `mlp.py` is CPU-only: tensors never moved to a device, batch 256, Adam, no schedule | a GPU would not help at all | `fable.nn`: device auto-detect (CUDA/MPS/CPU), data resident on GPU, bf16/fp16 autocast, AdamW + one-cycle, early stopping on val PR-AUC, pickles to CPU |
| 6 | XGBoost `tree_method="hist"` CPU, `n_jobs=2` | slow for 1,500 rounds × grid × folds | `device="cuda"` when available |
| 7 | Feature sets only A / B; no mechanism to test one addition at a time | cannot answer "did adding X help?" | `config.FEATURE_STAGES` S0…S5 — each adds one group (sound → +text → +chat → +visual → +context → +temporal); report prints Δ per stage |
| 8 | Over-fitting not measured | cannot explain LR-vs-NN differences | train PR-AUC vs test PR-AUC gap per model, learning curve, parameter counts |
| 9 | Results overwrite each other in `results/` | runs not comparable | `results/<run>/` with `summary.csv`, `per_video.csv`, models, predictions, histories, `REPORT.md` |

What was **kept** because it is right: per-video z-score normalisation (shared with the app), the ±2 context
window, the hidden-signal training copies, moment detection / clip ranges / threshold tuning on validation videos
(identical constants, so numbers are comparable with `clip.py`).

## 4. Expected outcome and how to read it

With 40 training videos (~17 k rows, strong within-video correlation) and 10 % label noise from thresholding a
replay curve, expect **PR-AUC ≈ 0.15–0.30** (chance 0.10) and **ROC-AUC ≈ 0.60–0.72** for the best models; moment
F1 around 0.3–0.5. Numbers far above that on the fixed split with 5 test videos are luck, not skill — check the
CV table and the CIs. Logistic Regression / XGBoost are expected to tie with or beat the networks at this data
size; the report's §6 quantifies that with paired bootstrap intervals and the train/test gap. The sequence net
(BiGRU) is the model most likely to overtake once 200+ videos are available — re-run `run_all.sh` after each batch.

## 5. GPU plan (self-hosted workstation)

The project will train on a self-hosted GPU, not on EC2. Only the small artifacts are needed there
(`features/`, `labels/`, `meta/` ≈ 10 MB, or the frozen `AI_FABLE/data/*.csv`); raw videos and WAVs stay on EC2/S3.
Steps are in `GPU_SETUP.md`. What the GPU accelerates: the MLP / BiGRU sweeps (10–50×), XGBoost (3–10×); scikit-learn
models stay on CPU and are fast anyway at this scale.
