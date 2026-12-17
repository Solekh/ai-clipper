# AI_FABLE — GPU-ready training & benchmark pipeline for AI Clipper

Finds the most-replayed moments of long videos from sound / speech / chat / face features. This folder replaces
the training half of `../AI-project` (steps 4–5); data collection, labelling and feature extraction stay there.
Read `ANALYSIS.md` for the review of the current state, `GPU_SETUP.md` for the GPU machine, `PROJECT_REPORT.md`
for the consolidated project document.

```
AI_FABLE/
  fable/config.py     paths, feature groups, FEATURE_STAGES (incremental feature engineering), split ratios
  fable/data.py       join + validate feature/label CSVs -> data/dataset.csv, data/videos.csv
  fable/splits.py     80/10/10 video-level, channel-grouped, APPEND-ONLY split with 100-video batches; grouped K-fold
  fable/features.py   per-video normalisation, context window, temporal features, stage matrices
  fable/metrics.py    piece / ranking / moment metrics, threshold tuning, bootstrap CIs
  fable/models.py     model zoo: LR, Linear SVM, RBF SVM, k-NN, RF, Extra-Trees, XGBoost, (LightGBM), MLP, BiGRU
  fable/nn.py         PyTorch models (GPU, AMP, early stopping); fable/device.py GPU detection
  fable/train.py      fixed-split + cross-validated benchmark over stages x models x seeds; learning curve
  fable/report.py     REPORT.md + plots + "why does LR/XGBoost win?" analysis
  scripts/            check_gpu.py, run_all.sh, predict.py, make_synthetic.py
  tests/              pytest on synthetic data (no videos needed)
  data/               frozen dataset + split (created by fable.prepare)
  results/<run>/      everything a run produces
```

## Quick start

```bash
cd AI_FABLE
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # GPU box; plain `pip install torch` on CPU
pip install -r requirements.txt
python -m pytest tests -q              # ~30 s, synthetic data
python scripts/check_gpu.py
bash scripts/run_all.sh                # full benchmark  (add --quick for a 5-10 min smoke test)
```

Open `results/benchmark/REPORT.md`.

## Step by step

| Step | Command | Output |
|---|---|---|
| 1. Freeze labelled dataset + split | `python -m fable.prepare` | `data/dataset.csv`, `data/videos.csv`, `data/split.csv` (validates the 10 % label rule, no channel leakage, 80/10/10) |
| 2. Feature-engineering sweep | `python -m fable.train --stages all --models LR XGB MLP` | PR-AUC / moment F1 per stage S0…S5 with Δ vs previous stage |
| 3. Classical + neural benchmark | `python -m fable.train --stages S4 S5 --models all --seeds 3` | fixed 80/10/10 numbers **and** 5-fold grouped CV numbers with 95 % CIs |
| 4. Learning curve | `python -m fable.train --learning-curve` | metric vs number of training videos (what the next 100 videos will buy) |
| 5. Report | `python -m fable.report` | `REPORT.md`, `benchmark_table.csv`, `plots/*.png` |
| 6. Use a model | `python scripts/predict.py --model results/benchmark/models/<file>.pkl --features <id>.csv` | moments + score CSV |

Options: `--quick`, `--seeds N`, `--protocol fixed|cv|both`, `--folds K`, `--batches 1 2` (only the first N batches of
100 videos), `--no-copies`, `--run NAME`. Model aliases: `LR LSVM SVM KNN RF ET XGB LGB MLP GRU RANDOM LOUD`.

## Adding the next 100 videos

1. In AI-project: collect → `labels.py` → `build_dataset.py` as before.
2. `python -m fable.prepare` — new videos are validated, appended to `data/split.csv` as **batch 2** keeping all
   previous assignments (test videos never move).
3. `bash scripts/run_all.sh` with `FABLE_RUN=benchmark_b2` and compare `REPORT.md` files; or `--batches 1` to
   reproduce the old result on the new code.

## Adding a feature experiment

Add a raw column to the feature CSVs (and `config.GROUPS`) or a transform in `features.py`, then add a line to
`config.FEATURE_STAGES`. The train / report code picks it up and shows whether it helped (per model, with CIs).

## Metrics in one line

PR-AUC (headline, chance ≈ 0.10) · ROC-AUC · piece F1 / precision / recall / balanced accuracy / MCC at the tuned
threshold · Brier · Spearman ρ vs replay curve · AP@15 · P@10 % · **moment precision / recall / F1** (would the Short
we cut contain a real most-replayed moment?). Everything is per video → mean → 95 % bootstrap CI.
