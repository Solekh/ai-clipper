# AI Clipper on Mr. HiSum — learning curve

Data: Mr. HiSum (NeurIPS 2023, CC BY 4.0) labels + YouTube-8M frame features (rgb 1024 + audio 128, 1 fps). Pieces of 10 s, label = top 10 % by Most Replayed per video, first/last 2 % ignored (same rule as AI Clipper).
Train pool 1729 videos, validation 100, fixed test 200. Features: PCA-128 of piece mean/std + ±2 piece context + position.
Note: YouTube-8M features cover only the first ~5-6 minutes of each video, and there is no chat/face/transcript signal — numbers are NOT directly comparable with the 50/165-video AI Clipper runs, only the trend with more videos is.

## Learning curve (mean over seeds; CI over test videos for the largest size)

| Model | 50 videos | 165 videos | 500 videos | 1000 videos | 1729 videos |
|---|---|---|---|---|---|
| Logistic regression | PR-AUC 0.259 / F1 0.356 | PR-AUC 0.253 / F1 0.455 | PR-AUC 0.264 / F1 0.455 | PR-AUC 0.270 / F1 0.443 | PR-AUC 0.293 / F1 0.420 |
| MLP (PyTorch, GPU) | PR-AUC 0.272 / F1 0.354 | PR-AUC 0.264 / F1 0.385 | PR-AUC 0.250 / F1 0.398 | PR-AUC 0.273 / F1 0.408 | PR-AUC 0.289 / F1 0.399 |
| XGBoost | PR-AUC 0.223 / F1 0.435 | PR-AUC 0.255 / F1 0.440 | PR-AUC 0.291 / F1 0.428 | PR-AUC 0.293 / F1 0.428 | PR-AUC 0.298 / F1 0.375 |
| Random scores | PR-AUC 0.263 / F1 0.523 |

## Largest training set (1729 videos), 95 % bootstrap CI over 200 test videos

| Model | PR-AUC | Moment F1 | Spearman ρ | top-3 recall |
|---|---|---|---|---|
| Logistic regression | 0.293 [0.260, 0.324] | 0.420 [0.373, 0.465] | 0.005 | 0.623 |
| MLP (PyTorch, GPU) | 0.289 [0.257, 0.322] | 0.399 [0.344, 0.454] | 0.075 | 0.618 |
| XGBoost | 0.298 [0.263, 0.334] | 0.375 [0.321, 0.429] | 0.031 | 0.646 |

![learning curve](plots/learning_curve.png)
