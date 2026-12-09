# AI_FABLE benchmark report — run `benchmark`

Generated from `/workspace/fable/AI_FABLE/results/benchmark`. Device used for training: `PyTorch 2.14.1+cu132 | python 3.12.16 | device: cuda`. Seeds: [0, 1, 2]. 

## 1. Dataset

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Videos | 38 | 6 | 6 | 50 |
| with chat | 7 | 0 | 3 | 10 |
| with faces | 29 | 3 | 6 | 38 |
| usable 10-s pieces | 16,343 | 1,867 | 3,440 | 21,650 |

Highlight pieces (label 1): 2,161 = 10.0% of usable pieces (by construction: top 10 % replay per video). Real moments per video: 7.8 (min 3, max 12). Chance level: PR-AUC ≈ 0.10, ROC-AUC = 0.50, P@10 % ≈ 0.10.

Feature stages (inputs per piece): `S0_sound` = 5, `S1_+text` = 8, `S2_+chat (set A)` = 11, `S3_+visual (set B)` = 18, `S4_+context±2` = 90, `S5_+temporal` = 146

## 2. Evaluation protocol

* **fixed** – frozen 80/10/10 video-level, channel-grouped split. Hyper-parameters and the decision threshold are chosen on the validation videos; test videos are used once.
* **cv** – channel-grouped 5-fold cross-validation over all videos (inner validation split for early stopping / threshold). Each video is a test video once → the headline numbers. With only a handful of fixed test videos the fixed-split numbers alone would be dominated by which 5 videos landed in the test set.
* Every metric is computed **per video**, then averaged (a 90-minute video does not outweigh a 20-minute one); `[lo, hi]` = 95 % bootstrap CI over videos. Stochastic models are averaged over seeds.
* Metrics: **PR-AUC** (threshold-free, the right metric for a 10 % positive class), ROC-AUC, piece F1 / precision / recall / balanced accuracy / MCC at the tuned threshold, Brier score, Spearman ρ vs the replay curve, AP@15, P@10 %, and **moment precision / recall / F1** (would the Shorts we cut contain a real most-replayed moment?).

## 3a. Benchmark — CV protocol, final stage `S5_+temporal`

| Model | Family | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Moment F1 [95 % CI] | Moment P / R | Piece F1 | Bal. acc | MCC | Brier | ρ | P@10 % | train PR-AUC | fit s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Extra trees **★** | trees | 0.211 [0.184, 0.239] | 0.632 [0.602, 0.662] | 0.325 [0.285, 0.362] | 0.276 / 0.462 | 0.205 | 0.578 | 0.106 | 0.169 | 0.233 | 0.210 | 0.962 | 1.212 | - |
| Random forest | trees | 0.197 [0.170, 0.229] | 0.617 [0.586, 0.647] | 0.333 [0.292, 0.373] | 0.257 / 0.518 | 0.212 | 0.582 | 0.105 | 0.092 | 0.215 | 0.189 | 1.000 | 3.167 | - |
| XGBoost | boosting | 0.190 [0.166, 0.217] | 0.609 [0.580, 0.636] | 0.344 [0.309, 0.380] | 0.281 / 0.486 | 0.210 | 0.570 | 0.098 | 0.235 | 0.203 | 0.185 | 0.238 | 0.486 | - |
| Linear SVM | linear | 0.187 [0.166, 0.211] | 0.606 [0.574, 0.637] | 0.301 [0.258, 0.343] | 0.273 / 0.397 | 0.184 | 0.564 | 0.090 | 0.089 | 0.199 | 0.201 | 0.208 | 2.309 | - |
| Logistic regression | linear | 0.187 [0.165, 0.210] | 0.607 [0.575, 0.637] | 0.303 [0.261, 0.343] | 0.272 / 0.403 | 0.181 | 0.559 | 0.087 | 0.236 | 0.200 | 0.204 | 0.208 | 0.534 | - |
| BiGRU sequence net (PyTorch, GPU) | neural | 0.174 [0.156, 0.194] | 0.606 [0.577, 0.635] | 0.317 [0.285, 0.349] | 0.269 / 0.462 | 0.202 | 0.563 | 0.088 | 0.237 | 0.149 | 0.178 | 0.286 | 1.902 | - |
| RBF SVM | kernel | 0.174 [0.154, 0.195] | 0.603 [0.573, 0.632] | 0.317 [0.280, 0.353] | 0.247 / 0.488 | 0.210 | 0.575 | 0.099 | 0.123 | 0.173 | 0.179 | 0.439 | 9.395 | - |
| MLP (PyTorch, GPU) | neural | 0.164 [0.149, 0.180] | 0.595 [0.570, 0.618] | 0.319 [0.284, 0.354] | 0.240 / 0.552 | 0.201 | 0.568 | 0.085 | 0.242 | 0.152 | 0.167 | 0.209 | 4.127 | - |
| k-NN | neighbours | 0.162 [0.145, 0.180] | 0.577 [0.551, 0.602] | 0.329 [0.289, 0.366] | 0.243 / 0.569 | 0.203 | 0.557 | 0.084 | 0.089 | 0.108 | 0.162 | 1.000 | 0.316 | - |
| LightGBM | boosting | 0.144 [0.131, 0.156] | 0.558 [0.531, 0.584] | 0.340 [0.302, 0.379] | 0.253 / 0.589 | 0.189 | 0.548 | 0.070 | 0.090 | 0.082 | 0.140 | 0.184 | 0.856 | - |
| Loudest pieces (rule) | baseline | 0.126 [0.111, 0.142] | 0.500 [0.472, 0.528] | 0.301 [0.273, 0.330] | 0.211 / 0.601 | 0.150 | 0.496 | -0.002 | 0.259 | -0.003 | 0.118 | - | 0.000 | - |
| Random scores | baseline | 0.111 [0.106, 0.118] | 0.499 [0.485, 0.513] | 0.321 [0.296, 0.349] | 0.210 / 0.769 | 0.154 | 0.500 | 0.001 | 0.335 | 0.010 | 0.088 | - | 0.000 | - |

![models](plots/models_cv_S5__temporal.png)

![per video](plots/per_video_cv_S5__temporal.png)

## 3b. Benchmark — FIXED protocol, final stage `S5_+temporal`

| Model | Family | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Moment F1 [95 % CI] | Moment P / R | Piece F1 | Bal. acc | MCC | Brier | ρ | P@10 % | train PR-AUC | fit s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random forest **★** | trees | 0.151 [0.119, 0.196] | 0.562 [0.512, 0.612] | 0.342 [0.290, 0.393] | 0.231 / 0.697 | 0.190 | 0.547 | 0.061 | 0.093 | 0.153 | 0.134 | 1.000 | 3.852 | - |
| XGBoost | boosting | 0.138 [0.112, 0.166] | 0.556 [0.496, 0.619] | 0.324 [0.251, 0.407] | 0.245 / 0.513 | 0.168 | 0.528 | 0.035 | 0.243 | 0.172 | 0.125 | 0.196 | 0.476 | - |
| Extra trees | trees | 0.136 [0.105, 0.183] | 0.547 [0.469, 0.621] | 0.218 [0.117, 0.327] | 0.169 / 0.356 | 0.109 | 0.526 | 0.023 | 0.155 | 0.177 | 0.129 | 0.960 | 1.474 | - |
| RBF SVM | kernel | 0.135 [0.102, 0.180] | 0.559 [0.486, 0.621] | 0.318 [0.253, 0.367] | 0.220 / 0.612 | 0.168 | 0.530 | 0.039 | 0.115 | 0.090 | 0.127 | 0.419 | 9.375 | - |
| Logistic regression | linear | 0.135 [0.101, 0.178] | 0.551 [0.484, 0.622] | 0.297 [0.235, 0.354] | 0.221 / 0.491 | 0.158 | 0.542 | 0.053 | 0.213 | 0.195 | 0.141 | 0.204 | 0.661 | - |
| Linear SVM | linear | 0.134 [0.102, 0.177] | 0.552 [0.485, 0.622] | 0.300 [0.239, 0.357] | 0.225 / 0.491 | 0.157 | 0.541 | 0.053 | 0.091 | 0.197 | 0.138 | 0.205 | 2.465 | - |
| BiGRU sequence net (PyTorch, GPU) | neural | 0.134 [0.102, 0.181] | 0.516 [0.431, 0.603] | 0.265 [0.199, 0.331] | 0.207 / 0.418 | 0.143 | 0.519 | 0.020 | 0.246 | 0.071 | 0.125 | 0.257 | 2.051 | 283,521 |
| MLP (PyTorch, GPU) | neural | 0.131 [0.102, 0.173] | 0.536 [0.480, 0.597] | 0.289 [0.227, 0.342] | 0.200 / 0.563 | 0.162 | 0.533 | 0.040 | 0.226 | 0.081 | 0.123 | 0.200 | 4.602 | 1,655,809 |
| k-NN | neighbours | 0.129 [0.095, 0.172] | 0.505 [0.424, 0.590] | 0.288 [0.245, 0.336] | 0.191 / 0.634 | 0.134 | 0.497 | -0.007 | 0.091 | 0.045 | 0.122 | 1.000 | 0.357 | - |
| LightGBM | boosting | 0.120 [0.107, 0.133] | 0.531 [0.495, 0.562] | 0.243 [0.197, 0.285] | 0.184 / 0.427 | 0.110 | 0.503 | -0.001 | 0.090 | 0.138 | 0.102 | 0.229 | 0.863 | - |
| Random scores | baseline | 0.111 [0.101, 0.125] | 0.510 [0.482, 0.542] | 0.295 [0.256, 0.340] | 0.181 / 0.816 | 0.159 | 0.497 | -0.004 | 0.338 | 0.000 | 0.117 | - | 0.000 | - |
| Loudest pieces (rule) | baseline | 0.108 [0.092, 0.126] | 0.495 [0.453, 0.538] | 0.311 [0.260, 0.359] | 0.198 / 0.751 | 0.137 | 0.485 | -0.021 | 0.258 | -0.005 | 0.089 | - | 0.000 | - |

![models](plots/models_fixed_S5__temporal.png)

![per video](plots/per_video_fixed_S5__temporal.png)

## 4. Incremental feature engineering (each stage adds to the previous one)

**CV** — PR-AUC (Δ vs previous stage):

| Stage | inputs | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 5 | 0.130 | 0.138 | 0.134 | - | - | - | - | - | - | - |
| S1_+text | 8 | 0.146 (+0.015) | 0.140 (+0.002) | 0.137 (+0.003) | - | - | - | - | - | - | - |
| S2_+chat (set A) | 11 | 0.147 (+0.001) | 0.142 (+0.003) | 0.132 (-0.005) | - | - | - | - | - | - | - |
| S3_+visual (set B) | 18 | 0.157 (+0.010) | 0.139 (-0.004) | 0.156 (+0.024) | - | - | - | - | - | - | - |
| S4_+context±2 | 90 | 0.173 (+0.016) | 0.154 (+0.015) | 0.159 (+0.003) | 0.174 | 0.167 | 0.158 | 0.172 | 0.188 | 0.120 | 0.174 |
| S5_+temporal | 146 | 0.187 (+0.014) | 0.190 (+0.036) | 0.164 (+0.005) | 0.187 (+0.014) | 0.174 (+0.007) | 0.162 (+0.003) | 0.197 (+0.025) | 0.211 (+0.022) | 0.144 (+0.023) | 0.174 (+0.000) |

Moment F1 per stage:

| Stage | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 0.311 | 0.329 | 0.270 | - | - | - | - | - | - | - |
| S1_+text | 0.314 | 0.335 | 0.331 | - | - | - | - | - | - | - |
| S2_+chat (set A) | 0.307 | 0.322 | 0.293 | - | - | - | - | - | - | - |
| S3_+visual (set B) | 0.341 | 0.244 | 0.343 | - | - | - | - | - | - | - |
| S4_+context±2 | 0.336 | 0.299 | 0.331 | 0.347 | 0.357 | 0.344 | 0.321 | 0.300 | 0.316 | 0.317 |
| S5_+temporal | 0.303 | 0.344 | 0.319 | 0.301 | 0.317 | 0.329 | 0.333 | 0.325 | 0.340 | 0.317 |

![stages](plots/stage_progression_cv.png)

**FIXED** — PR-AUC (Δ vs previous stage):

| Stage | inputs | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 5 | 0.107 | 0.106 | 0.105 | - | - | - | - | - | - | - |
| S1_+text | 8 | 0.126 (+0.019) | 0.111 (+0.005) | 0.119 (+0.014) | - | - | - | - | - | - | - |
| S2_+chat (set A) | 11 | 0.136 (+0.010) | 0.116 (+0.005) | 0.119 (+0.000) | - | - | - | - | - | - | - |
| S3_+visual (set B) | 18 | 0.135 (-0.001) | 0.112 (-0.004) | 0.126 (+0.007) | - | - | - | - | - | - | - |
| S4_+context±2 | 90 | 0.130 (-0.006) | 0.127 (+0.015) | 0.124 (-0.002) | 0.130 | 0.129 | 0.129 | 0.139 | 0.132 | 0.109 | 0.134 |
| S5_+temporal | 146 | 0.135 (+0.005) | 0.138 (+0.011) | 0.131 (+0.007) | 0.134 (+0.005) | 0.135 (+0.006) | 0.129 (-0.000) | 0.151 (+0.012) | 0.136 (+0.004) | 0.120 (+0.011) | 0.134 (+0.000) |

Moment F1 per stage:

| Stage | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 0.296 | 0.263 | 0.304 | - | - | - | - | - | - | - |
| S1_+text | 0.313 | 0.303 | 0.294 | - | - | - | - | - | - | - |
| S2_+chat (set A) | 0.301 | 0.287 | 0.305 | - | - | - | - | - | - | - |
| S3_+visual (set B) | 0.299 | 0.260 | 0.316 | - | - | - | - | - | - | - |
| S4_+context±2 | 0.304 | 0.285 | 0.274 | 0.306 | 0.255 | 0.371 | 0.302 | 0.212 | 0.274 | 0.265 |
| S5_+temporal | 0.297 | 0.324 | 0.289 | 0.300 | 0.318 | 0.288 | 0.342 | 0.218 | 0.243 | 0.265 |

![stages](plots/stage_progression_fixed.png)

## 5. Robustness (fixed test videos, moment F1)

| Model | chat videos | no-chat videos | chat videos, chat hidden | face videos | no-face videos |
|---|---|---|---|---|---|
| Random forest | 0.340 | 0.344 | 0.321 | 0.342 | - |
| XGBoost | 0.288 | 0.359 | 0.288 | 0.324 | - |
| Extra trees | 0.139 | 0.296 | 0.204 | 0.218 | - |
| RBF SVM | 0.329 | 0.308 | 0.290 | 0.318 | - |
| Logistic regression | 0.280 | 0.314 | 0.270 | 0.297 | - |
| Linear SVM | 0.286 | 0.314 | 0.275 | 0.300 | - |
| BiGRU sequence net (PyTorch, GPU) | 0.255 | 0.275 | 0.219 | 0.265 | - |
| MLP (PyTorch, GPU) | 0.297 | 0.282 | 0.287 | 0.289 | - |
| k-NN | 0.269 | 0.308 | 0.284 | 0.288 | - |
| LightGBM | 0.217 | 0.269 | 0.217 | 0.243 | - |
| Random scores | 0.285 | 0.305 | 0.285 | 0.295 | - |
| Loudest pieces (rule) | 0.287 | 0.335 | 0.287 | 0.311 | - |

A collapse in the 'chat hidden' column would mean the model treats *no chat* as *boring*; small drops are expected.

## 6. Which model is best — and does Logistic Regression / XGBoost beat the networks?

**Best model by PR-AUC (cv, S5_+temporal): Extra trees** with PR-AUC 0.211 [0.184, 0.239], ROC-AUC 0.632, moment F1 0.325.
* Logistic regression − BiGRU sequence net (PyTorch, GPU): ΔPR-AUC +0.012, 95 % CI [-0.008, +0.034] → Logistic regression is NOT distinguishable on this many videos.
* XGBoost − BiGRU sequence net (PyTorch, GPU): ΔPR-AUC +0.015, 95 % CI [-0.009, +0.042] → XGBoost is NOT distinguishable on this many videos.
* Logistic regression − XGBoost: ΔPR-AUC -0.003, 95 % CI [-0.029, +0.022] → Logistic regression is NOT distinguishable on this many videos.

**Why a simple model can match or beat the networks here**
1. *Dataset size vs dimensionality*: ~34,496 training rows (after hidden-signal copies) and 146 inputs → ~236 rows per input, but only **38 independent videos**. Rows inside a video are strongly correlated (10-second neighbours share the same speaker, topic and loudness), so the *effective* sample size is far smaller than the row count suggests. Low-capacity models (LR: 147 parameters) have less to over-fit than an MLP with 1,655,809 parameters.
2. *Over-fitting (train PR-AUC → test PR-AUC)*: k-NN: 1.00 → 0.16 (gap +0.84), Random forest: 1.00 → 0.20 (gap +0.80), Extra trees: 0.96 → 0.21 (gap +0.75), RBF SVM: 0.44 → 0.17 (gap +0.27), BiGRU sequence net (PyTorch, GPU): 0.29 → 0.17 (gap +0.11), XGBoost: 0.24 → 0.19 (gap +0.05), MLP (PyTorch, GPU): 0.21 → 0.16 (gap +0.05), LightGBM: 0.18 → 0.14 (gap +0.04), Logistic regression: 0.21 → 0.19 (gap +0.02), Linear SVM: 0.21 → 0.19 (gap +0.02). A large gap with no test gain is memorisation of training videos, not learning.
3. *Linear separability*: the linear model already captures 80 % of the ROC-AUC lift above chance achieved by the best model (0.607 vs 0.632). Per-video z-scoring plus the ±2 context window already *linearises* most of the signal ("louder, faster, more laughter than this video's normal"), so there is little non-linear structure left for deep models to exploit.
4. *Label noise*: the target is YouTube's replay heat-map thresholded at the top 10 %. Pieces at rank 9-11 % are near-identical but get opposite labels, and replay behaviour depends on things no audio/visual feature can see (thumbnail, title, external links). This caps every model's achievable PR-AUC and favours smooth, well-regularised decision functions.
5. *Class imbalance + per-video evaluation*: with ~43 positives per video, a handful of pieces decide each video's score; the CIs above show how wide that uncertainty still is. The sequence model and the larger MLPs should be re-evaluated once the next 100-video batches arrive (see the learning curve).
6. *Where the networks stand*: best neural model = BiGRU sequence net (PyTorch, GPU) (PR-AUC 0.174, best epoch ≈ 11). Early stopping on validation PR-AUC, dropout, weight decay and label smoothing are already applied; the remaining gap (if any) is data, not optimisation.

![curves](plots/curves_S5__temporal.png)

### Learning curve (what to expect from the next 100-video batches)

![learning curve](plots/learning_curve.png)

If the test curve is still rising at 100 % of the current training videos, more data is the most valuable next step; a widening dotted/solid gap means a model memorises rather than generalises.

### What the models look at

![imp](plots/importance_XGBoost_S5__temporal.png)
![imp](plots/importance_Logistic_regression_S5__temporal.png)
![imp](plots/importance_Random_forest_S5__temporal.png)

### Neural-network training curves

![train](plots/training_S0_sound__MLP__PyTorch__GPU.png)
![train](plots/training_S1__text__MLP__PyTorch__GPU.png)
![train](plots/training_S2__chat__set_A__MLP__PyTorch__GPU.png)
![train](plots/training_S3__visual__set_B__MLP__PyTorch__GPU.png)
![train](plots/training_S4__context_2__BiGRU_sequence_net__PyTorch__GPU.png)
![train](plots/training_S4__context_2__MLP__PyTorch__GPU.png)
![train](plots/training_S5__temporal__BiGRU_sequence_net__PyTorch__GPU.png)
![train](plots/training_S5__temporal__MLP__PyTorch__GPU.png)

### One test video end-to-end

![example](plots/example_video.png)

## 7. Files

* `benchmark_table.csv` – every number in this report; `summary.csv` – with CIs; `per_video.csv` – per video × model × seed × fold
* `models/*.pkl` – trained models of the fixed protocol (first seed) with threshold and feature names
* `preds__*.json` – test-video scores; `history__*.json` – NN training curves; `learning_curve.csv`
