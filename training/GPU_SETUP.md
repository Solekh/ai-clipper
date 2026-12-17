# GPU_SETUP — training on a self-hosted GPU workstation

Target: a lab / personal machine with an NVIDIA GPU (any card with ≥ 4 GB works; the models are small).
EC2 stays the data-collection box; nothing here needs the raw videos.

## 1. What to copy to the GPU machine

Either the frozen AI_FABLE tables (smallest):

```bash
# on the GPU machine
rsync -av ubuntu@EC2_HOST:/home/ubuntu/AI_FABLE/ ./AI_FABLE/ --exclude results --exclude .venv
```

or the source folders (then `python -m fable.prepare` rebuilds the tables):

```bash
rsync -av ubuntu@EC2_HOST:/home/ubuntu/AI-project/data/{features,labels,meta} ./clipper_data/
export FABLE_DATA=$PWD/clipper_data       # tells AI_FABLE where features/labels/meta are
```

From S3 (private bucket, use a read-only IAM user; never copy cookies or root keys):

```bash
aws s3 sync s3://projectaidataset/ai-clipper/datasets/v1/data/features clipper_data/features
aws s3 sync s3://projectaidataset/ai-clipper/datasets/v1/data/labels   clipper_data/labels
aws s3 sync s3://projectaidataset/ai-clipper/datasets/v1/data/meta     clipper_data/meta
```

## 2. Drivers and Python

1. NVIDIA driver ≥ 535 (`nvidia-smi` must work). No separate CUDA toolkit install is needed — the PyTorch wheel ships its own.
2. Python 3.10–3.12 recommended (3.14 works for PyTorch/XGBoost but LightGBM wheels may be missing).

```bash
cd AI_FABLE
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA 12.x build (cu121/cu126 also fine)
pip install -r requirements.txt
python scripts/check_gpu.py
```

Expected output:

```
PyTorch 2.x+cu124 | python 3.12 | device: cuda
  GPU: NVIDIA GeForce RTX 4070, 12.0 GiB, CUDA 12.4, cuDNN 9xxxx, bf16 yes
XGBoost device: cuda
50 x (20000x200)@(200x200) on cuda: 0.0xx s  (xxxx GFLOP/s)
GPU OK. Run: bash scripts/run_all.sh
```

If it prints `device: cpu`: the CPU wheel of torch is installed → `pip uninstall torch` and repeat the `--index-url` install.
On Windows without WSL use PowerShell equivalents or run the Python commands from `scripts/run_all.sh` one by one.

## 3. Run

```bash
bash scripts/run_all.sh            # full benchmark; ~20-40 min on one consumer GPU (CPU models dominate)
FABLE_SEEDS=5 bash scripts/run_all.sh
python -m fable.train --models MLP GRU --stages S4 S5 --seeds 5 --run nn_sweep   # NN-only sweep
```

Device override: `FABLE_DEVICE=cuda:1 python -m fable.train ...` or `FABLE_DEVICE=cpu` to compare.

## 4. How the GPU is used

| Component | On GPU? | Notes |
|---|---|---|
| `TabularMLP` | yes | whole training matrix resident on the GPU, batch 512, bf16 autocast (fp16 + GradScaler on older cards), TF32 matmuls, one-cycle LR, early stopping |
| `SequenceNet` (Conv1d + BiGRU) | yes | trains on random 20-minute crops, 8 videos per batch; cuDNN GRU |
| XGBoost | yes | `device="cuda"`, `tree_method="hist"` |
| scikit-learn models (LR, SVM, k-NN, RF, ET) | no | CPU; seconds each at this data size |
| Feature extraction (Whisper, MediaPipe) | not part of AI_FABLE | stays in AI-project; on the GPU box `faster-whisper` can use CUDA (`device="cuda", compute_type="float16"`) for the next batches |

Memory: < 1 GB of GPU memory for all AI_FABLE models. A saved model pickles its weights on CPU, so `models/*.pkl`
can be loaded on a laptop without a GPU (`scripts/predict.py`).

## 5. Alternatives if the workstation is unavailable

* **Kaggle** (free T4/P100, 30 h/week): upload `AI_FABLE/` + `data/*.csv` as a private dataset, notebook: `!pip install -r requirements.txt` then `!bash scripts/run_all.sh`. No secrets needed because the CSVs are already in the dataset.
* **Google Colab**: same, mount Drive, set `FABLE_RESULTS=/content/drive/MyDrive/fable_results`.
* **AWS g4dn.xlarge / g5.xlarge** with the Deep Learning AMI (≈ $0.5–1 /h) if an on-prem GPU never materialises.
