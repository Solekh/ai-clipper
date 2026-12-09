# AI_FABLE benchmark report — run `benchmark_v2`

Generated from `/workspace/fable/AI_FABLE/results/benchmark_v2`. Device used for training: `PyTorch 2.14.1+cu132 | python 3.12.16 | device: cuda`. Seeds: [0, 1, 2]. 

## 1. Dataset

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Videos | 132 | 17 | 16 | 165 |
| with chat | 8 | 0 | 3 | 11 |
| with faces | 104 | 10 | 15 | 129 |
| usable 10-s pieces | 46,090 | 4,642 | 5,381 | 56,113 |

Highlight pieces (label 1): 5,608 = 10.0% of usable pieces (by construction: top 10 % replay per video). Real moments per video: 7.6 (min 2, max 13). Chance level: PR-AUC ≈ 0.10, ROC-AUC = 0.50, P@10 % ≈ 0.10.

Feature stages (inputs per piece): `S0_sound` = 5, `S1_+text` = 8, `S2_+chat (set A)` = 11, `S3_+visual (set B)` = 18, `S4_+context±2` = 90, `S5_+temporal` = 146

## 2. Evaluation protocol

* **fixed** – frozen 80/10/10 video-level, channel-grouped split. Hyper-parameters and the decision threshold are chosen on the validation videos; test videos are used once.
* **cv** – channel-grouped 5-fold cross-validation over all videos (inner validation split for early stopping / threshold). Each video is a test video once → the headline numbers. With only a handful of fixed test videos the fixed-split numbers alone would be dominated by which 5 videos landed in the test set.
* Every metric is computed **per video**, then averaged (a 90-minute video does not outweigh a 20-minute one); `[lo, hi]` = 95 % bootstrap CI over videos. Stochastic models are averaged over seeds.
* Metrics: **PR-AUC** (threshold-free, the right metric for a 10 % positive class), ROC-AUC, piece F1 / precision / recall / balanced accuracy / MCC at the tuned threshold, Brier score, Spearman ρ vs the replay curve, AP@15, P@10 %, and **moment precision / recall / F1** (would the Shorts we cut contain a real most-replayed moment?).

## 3a. Benchmark — CV protocol, final stage `S5_+temporal`

| Model | Family | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Moment F1 [95 % CI] | Moment P / R | Piece F1 | Bal. acc | MCC | Brier | ρ | P@10 % | train PR-AUC | fit s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Extra trees **★** | trees | 0.201 [0.188, 0.215] | 0.631 [0.615, 0.648] | 0.390 [0.370, 0.411] | 0.333 / 0.540 | 0.233 | 0.592 | 0.129 | 0.110 | 0.224 | 0.198 | 1.000 | 4.076 | - |
| Linear SVM | linear | 0.198 [0.185, 0.211] | 0.624 [0.607, 0.641] | 0.375 [0.352, 0.397] | 0.312 / 0.529 | 0.225 | 0.587 | 0.116 | 0.089 | 0.223 | 0.191 | 0.176 | 5.214 | - |
| Logistic regression | linear | 0.197 [0.184, 0.211] | 0.624 [0.607, 0.641] | 0.375 [0.353, 0.397] | 0.310 / 0.536 | 0.226 | 0.587 | 0.117 | 0.245 | 0.222 | 0.190 | 0.176 | 1.441 | - |
| BiGRU sequence net (PyTorch, GPU) | neural | 0.196 [0.181, 0.212] | 0.614 [0.597, 0.632] | 0.345 [0.325, 0.365] | 0.294 / 0.474 | 0.210 | 0.573 | 0.097 | 0.223 | 0.199 | 0.190 | 0.216 | 4.996 | - |
| Random forest | trees | 0.196 [0.182, 0.211] | 0.623 [0.607, 0.640] | 0.383 [0.362, 0.404] | 0.326 / 0.528 | 0.222 | 0.584 | 0.117 | 0.093 | 0.208 | 0.198 | 1.000 | 9.753 | - |
| XGBoost | boosting | 0.193 [0.179, 0.209] | 0.611 [0.594, 0.629] | 0.364 [0.345, 0.385] | 0.302 / 0.514 | 0.216 | 0.575 | 0.099 | 0.228 | 0.202 | 0.192 | 0.359 | 1.210 | - |
| MLP (PyTorch, GPU) | neural | 0.189 [0.176, 0.202] | 0.614 [0.598, 0.630] | 0.381 [0.360, 0.402] | 0.323 / 0.526 | 0.216 | 0.578 | 0.114 | 0.257 | 0.192 | 0.185 | 0.187 | 9.140 | - |
| RBF SVM | kernel | 0.171 [0.161, 0.182] | 0.609 [0.594, 0.625] | 0.359 [0.340, 0.377] | 0.296 / 0.520 | 0.215 | 0.576 | 0.105 | 0.127 | 0.180 | 0.174 | 0.235 | 8.918 | - |
| k-NN | neighbours | 0.165 [0.154, 0.177] | 0.576 [0.561, 0.590] | 0.365 [0.347, 0.383] | 0.289 / 0.561 | 0.200 | 0.558 | 0.085 | 0.090 | 0.120 | 0.161 | 1.000 | 0.839 | - |
| LightGBM | boosting | 0.151 [0.142, 0.160] | 0.571 [0.555, 0.588] | 0.358 [0.339, 0.377] | 0.276 / 0.570 | 0.201 | 0.555 | 0.072 | 0.090 | 0.113 | 0.152 | 0.152 | 2.243 | - |
| Loudest pieces (rule) | baseline | 0.126 [0.118, 0.134] | 0.489 [0.475, 0.504] | 0.350 [0.332, 0.368] | 0.253 / 0.636 | 0.152 | 0.489 | -0.013 | 0.259 | -0.010 | 0.117 | - | 0.000 | - |
| Random scores | baseline | 0.116 [0.112, 0.120] | 0.504 [0.495, 0.513] | 0.359 [0.341, 0.377] | 0.246 / 0.742 | 0.162 | 0.504 | 0.005 | 0.332 | 0.006 | 0.097 | - | 0.000 | - |

![models](plots/models_cv_S5__temporal.png)

![per video](plots/per_video_cv_S5__temporal.png)

## 3b. Benchmark — FIXED protocol, final stage `S5_+temporal`

| Model | Family | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Moment F1 [95 % CI] | Moment P / R | Piece F1 | Bal. acc | MCC | Brier | ρ | P@10 % | train PR-AUC | fit s | params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Random forest **★** | trees | 0.202 [0.158, 0.252] | 0.621 [0.573, 0.672] | 0.372 [0.314, 0.430] | 0.310 / 0.534 | 0.223 | 0.587 | 0.118 | 0.094 | 0.169 | 0.210 | 1.000 | 11.845 | - |
| MLP (PyTorch, GPU) | neural | 0.201 [0.155, 0.254] | 0.618 [0.572, 0.668] | 0.375 [0.323, 0.426] | 0.303 / 0.555 | 0.213 | 0.579 | 0.102 | 0.238 | 0.194 | 0.198 | 0.193 | 11.001 | 302,593 |
| Extra trees | trees | 0.191 [0.152, 0.234] | 0.621 [0.565, 0.682] | 0.360 [0.293, 0.430] | 0.298 / 0.499 | 0.222 | 0.602 | 0.130 | 0.109 | 0.187 | 0.193 | 1.000 | 7.287 | - |
| XGBoost | boosting | 0.189 [0.145, 0.240] | 0.602 [0.557, 0.651] | 0.386 [0.320, 0.458] | 0.332 / 0.512 | 0.217 | 0.583 | 0.104 | 0.219 | 0.178 | 0.170 | 0.388 | 1.401 | - |
| Linear SVM | linear | 0.187 [0.143, 0.238] | 0.602 [0.545, 0.659] | 0.368 [0.302, 0.437] | 0.319 / 0.481 | 0.191 | 0.558 | 0.077 | 0.089 | 0.184 | 0.192 | 0.177 | 5.453 | - |
| Logistic regression | linear | 0.187 [0.143, 0.237] | 0.601 [0.545, 0.659] | 0.367 [0.299, 0.436] | 0.317 / 0.481 | 0.192 | 0.560 | 0.080 | 0.243 | 0.183 | 0.190 | 0.177 | 1.587 | - |
| BiGRU sequence net (PyTorch, GPU) | neural | 0.184 [0.150, 0.226] | 0.612 [0.573, 0.659] | 0.369 [0.325, 0.416] | 0.324 / 0.491 | 0.215 | 0.581 | 0.103 | 0.226 | 0.189 | 0.179 | 0.226 | 5.524 | 72,129 |
| RBF SVM | kernel | 0.180 [0.149, 0.215] | 0.616 [0.574, 0.660] | 0.368 [0.318, 0.423] | 0.303 / 0.523 | 0.212 | 0.577 | 0.102 | 0.127 | 0.153 | 0.168 | 0.224 | 9.364 | - |
| k-NN | neighbours | 0.157 [0.129, 0.188] | 0.562 [0.513, 0.615] | 0.417 [0.362, 0.473] | 0.326 / 0.683 | 0.179 | 0.535 | 0.049 | 0.090 | 0.092 | 0.153 | 1.000 | 0.946 | - |
| LightGBM | boosting | 0.148 [0.129, 0.171] | 0.558 [0.520, 0.602] | 0.348 [0.298, 0.395] | 0.271 / 0.552 | 0.183 | 0.538 | 0.047 | 0.090 | 0.077 | 0.154 | 0.152 | 2.180 | - |
| Random scores | baseline | 0.127 [0.116, 0.138] | 0.542 [0.509, 0.571] | 0.364 [0.309, 0.425] | 0.250 / 0.760 | 0.190 | 0.543 | 0.053 | 0.325 | 0.022 | 0.107 | - | 0.000 | - |
| Loudest pieces (rule) | baseline | 0.120 [0.105, 0.136] | 0.485 [0.453, 0.517] | 0.402 [0.342, 0.463] | 0.289 / 0.734 | 0.153 | 0.482 | -0.021 | 0.259 | -0.005 | 0.116 | - | 0.000 | - |

![models](plots/models_fixed_S5__temporal.png)

![per video](plots/per_video_fixed_S5__temporal.png)

## 4. Incremental feature engineering (each stage adds to the previous one)

**CV** — PR-AUC (Δ vs previous stage):

| Stage | inputs | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 5 | 0.142 | 0.146 | 0.151 | - | - | - | - | - | - | - |
| S1_+text | 8 | 0.152 (+0.010) | 0.157 (+0.011) | 0.153 (+0.002) | - | - | - | - | - | - | - |
| S2_+chat (set A) | 11 | 0.154 (+0.002) | 0.158 (+0.001) | 0.154 (+0.001) | - | - | - | - | - | - | - |
| S3_+visual (set B) | 18 | 0.168 (+0.014) | 0.171 (+0.014) | 0.162 (+0.008) | - | - | - | - | - | - | - |
| S4_+context±2 | 90 | 0.188 (+0.021) | 0.189 (+0.018) | 0.181 (+0.020) | 0.188 | 0.165 | 0.161 | 0.187 | 0.188 | 0.135 | 0.196 |
| S5_+temporal | 146 | 0.197 (+0.009) | 0.193 (+0.004) | 0.189 (+0.007) | 0.198 (+0.010) | 0.171 (+0.006) | 0.165 (+0.004) | 0.196 (+0.009) | 0.201 (+0.013) | 0.151 (+0.015) | 0.196 (+0.000) |

Moment F1 per stage:

| Stage | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 0.368 | 0.371 | 0.368 | - | - | - | - | - | - | - |
| S1_+text | 0.375 | 0.386 | 0.366 | - | - | - | - | - | - | - |
| S2_+chat (set A) | 0.368 | 0.382 | 0.372 | - | - | - | - | - | - | - |
| S3_+visual (set B) | 0.377 | 0.367 | 0.353 | - | - | - | - | - | - | - |
| S4_+context±2 | 0.366 | 0.356 | 0.367 | 0.360 | 0.370 | 0.371 | 0.378 | 0.366 | 0.370 | 0.345 |
| S5_+temporal | 0.375 | 0.364 | 0.381 | 0.375 | 0.359 | 0.365 | 0.383 | 0.390 | 0.358 | 0.345 |

![stages](plots/stage_progression_cv.png)

**FIXED** — PR-AUC (Δ vs previous stage):

| Stage | inputs | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 5 | 0.133 | 0.136 | 0.132 | - | - | - | - | - | - | - |
| S1_+text | 8 | 0.156 (+0.024) | 0.141 (+0.005) | 0.149 (+0.017) | - | - | - | - | - | - | - |
| S2_+chat (set A) | 11 | 0.160 (+0.003) | 0.148 (+0.007) | 0.153 (+0.004) | - | - | - | - | - | - | - |
| S3_+visual (set B) | 18 | 0.180 (+0.021) | 0.164 (+0.016) | 0.174 (+0.021) | - | - | - | - | - | - | - |
| S4_+context±2 | 90 | 0.205 (+0.024) | 0.217 (+0.052) | 0.199 (+0.025) | 0.205 | 0.181 | 0.162 | 0.219 | 0.190 | 0.141 | 0.184 |
| S5_+temporal | 146 | 0.187 (-0.018) | 0.189 (-0.028) | 0.201 (+0.002) | 0.187 (-0.018) | 0.180 (-0.001) | 0.157 (-0.005) | 0.202 (-0.017) | 0.191 (+0.000) | 0.148 (+0.006) | 0.184 (+0.000) |

Moment F1 per stage:

| Stage | Logistic regression | XGBoost | MLP (PyTorch, GPU) | Linear SVM | RBF SVM | k-NN | Random forest | Extra trees | LightGBM | BiGRU sequence net (PyTorch, GPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0_sound | 0.354 | 0.398 | 0.357 | - | - | - | - | - | - | - |
| S1_+text | 0.397 | 0.383 | 0.378 | - | - | - | - | - | - | - |
| S2_+chat (set A) | 0.386 | 0.399 | 0.386 | - | - | - | - | - | - | - |
| S3_+visual (set B) | 0.423 | 0.387 | 0.355 | - | - | - | - | - | - | - |
| S4_+context±2 | 0.392 | 0.416 | 0.383 | 0.384 | 0.378 | 0.357 | 0.366 | 0.354 | 0.385 | 0.369 |
| S5_+temporal | 0.367 | 0.386 | 0.375 | 0.368 | 0.368 | 0.417 | 0.372 | 0.360 | 0.348 | 0.369 |

![stages](plots/stage_progression_fixed.png)

## 5. Robustness (fixed test videos, moment F1)

| Model | chat videos | no-chat videos | chat videos, chat hidden | face videos | no-face videos |
|---|---|---|---|---|---|
| Random forest | 0.289 | 0.392 | 0.278 | 0.381 | 0.244 |
| MLP (PyTorch, GPU) | 0.298 | 0.393 | 0.304 | 0.375 | 0.365 |
| Extra trees | 0.234 | 0.389 | 0.223 | 0.375 | 0.132 |
| XGBoost | 0.266 | 0.413 | 0.288 | 0.396 | 0.234 |
| Linear SVM | 0.258 | 0.394 | 0.136 | 0.367 | 0.381 |
| Logistic regression | 0.254 | 0.393 | 0.194 | 0.366 | 0.381 |
| BiGRU sequence net (PyTorch, GPU) | 0.283 | 0.389 | 0.254 | 0.366 | 0.403 |
| RBF SVM | 0.262 | 0.392 | 0.235 | 0.373 | 0.284 |
| k-NN | 0.360 | 0.430 | 0.266 | 0.424 | 0.320 |
| LightGBM | 0.216 | 0.378 | 0.229 | 0.342 | 0.438 |
| Random scores | 0.276 | 0.385 | 0.276 | 0.369 | 0.302 |
| Loudest pieces (rule) | 0.317 | 0.421 | 0.317 | 0.415 | 0.200 |

A collapse in the 'chat hidden' column would mean the model treats *no chat* as *boring*; small drops are expected.

## 6. Which model is best — and does Logistic Regression / XGBoost beat the networks?

**Best model by PR-AUC (cv, S5_+temporal): Extra trees** with PR-AUC 0.201 [0.188, 0.215], ROC-AUC 0.631, moment F1 0.390.
* Logistic regression − BiGRU sequence net (PyTorch, GPU): ΔPR-AUC +0.001, 95 % CI [-0.009, +0.010] → Logistic regression is NOT distinguishable on this many videos.
* XGBoost − BiGRU sequence net (PyTorch, GPU): ΔPR-AUC -0.003, 95 % CI [-0.015, +0.008] → XGBoost is NOT distinguishable on this many videos.
* Logistic regression − XGBoost: ΔPR-AUC +0.004, 95 % CI [-0.007, +0.015] → Logistic regression is NOT distinguishable on this many videos.

**Why a simple model can match or beat the networks here**
1. *Dataset size vs dimensionality*: ~89,886 training rows (after hidden-signal copies) and 146 inputs → ~616 rows per input, but only **132 independent videos**. Rows inside a video are strongly correlated (10-second neighbours share the same speaker, topic and loudness), so the *effective* sample size is far smaller than the row count suggests. Low-capacity models (LR: 147 parameters) have less to over-fit than an MLP with 302,593 parameters.
2. *Over-fitting (train PR-AUC → test PR-AUC)*: k-NN: 1.00 → 0.17 (gap +0.83), Random forest: 1.00 → 0.20 (gap +0.80), Extra trees: 1.00 → 0.20 (gap +0.80), XGBoost: 0.36 → 0.19 (gap +0.17), RBF SVM: 0.23 → 0.17 (gap +0.06), BiGRU sequence net (PyTorch, GPU): 0.22 → 0.20 (gap +0.02), LightGBM: 0.15 → 0.15 (gap +0.00), MLP (PyTorch, GPU): 0.19 → 0.19 (gap -0.00), Logistic regression: 0.18 → 0.20 (gap -0.02), Linear SVM: 0.18 → 0.20 (gap -0.02). A large gap with no test gain is memorisation of training videos, not learning.
3. *Linear separability*: the linear model already captures 94 % of the ROC-AUC lift above chance achieved by the best model (0.624 vs 0.631). Per-video z-scoring plus the ±2 context window already *linearises* most of the signal ("louder, faster, more laughter than this video's normal"), so there is little non-linear structure left for deep models to exploit.
4. *Label noise*: the target is YouTube's replay heat-map thresholded at the top 10 %. Pieces at rank 9-11 % are near-identical but get opposite labels, and replay behaviour depends on things no audio/visual feature can see (thumbnail, title, external links). This caps every model's achievable PR-AUC and favours smooth, well-regularised decision functions.
5. *Class imbalance + per-video evaluation*: with ~34 positives per video, a handful of pieces decide each video's score; the CIs above show how wide that uncertainty still is. The sequence model and the larger MLPs should be re-evaluated once the next 100-video batches arrive (see the learning curve).
6. *Where the networks stand*: best neural model = BiGRU sequence net (PyTorch, GPU) (PR-AUC 0.196, best epoch ≈ 14). Early stopping on validation PR-AUC, dropout, weight decay and label smoothing are already applied; the remaining gap (if any) is data, not optimisation.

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
