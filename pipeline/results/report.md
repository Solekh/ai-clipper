# AI Clipper - model comparison report

Run time: 0.1 min. Numbers are averages over test videos (and over random seeds; ± = spread between seeds).

## Dataset

| | Train | Validation | Test |
|---|---|---|---|
| Videos | 3 | 1 | 2 |
| with chat | 1 | 0 | 1 |
| with faces | 3 | 1 | 1 |

Pieces (10 s): 1,411; highlight pieces (label 1): 140 (9.9%); real moments per video: 6.2 on average (min 3, max 10). Class weight for highlights: 9.1.

## Comparison (test videos)

| Model | Set | Val score | **Test moment F1** | Moment precision | Moment recall | Piece precision | Piece recall | Clips / real moments | Top-3 recall | ρ | AP@15 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random scores | - | 0.25 | **0.29** ± 0.00 | 0.18 | 0.65 | 0.13 | 0.45 | 29.5 / 7.5 | 0.17 | 0.06 | 0.22 |
| Loudest pieces (no AI) | - | 0.36 | **0.00** ± 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.5 / 7.5 | 0.00 | -0.14 | 0.14 |
| Logistic regression | A | 0.41 | **0.30** ± 0.00 | 0.30 | 0.30 | 0.17 | 0.12 | 7.5 / 7.5 | 0.00 | 0.22 | 0.23 |
| Random forest | A | 0.42 | **0.36** ± 0.00 | 0.28 | 0.50 | 0.18 | 0.31 | 12.5 / 7.5 | 0.17 | 0.24 | 0.27 |
| XGBoost ✔ | A | 0.49 | **0.37** ± 0.00 | 0.29 | 0.50 | 0.12 | 0.78 | 16.0 / 7.5 | 0.17 | 0.07 | 0.17 |
| Our MLP (PyTorch) | A | 0.42 | **0.38** ± 0.00 | 0.37 | 0.40 | 0.24 | 0.31 | 10.0 / 7.5 | 0.17 | 0.26 | 0.29 |
| Logistic regression | B | 0.39 | **0.37** ± 0.00 | 0.50 | 0.30 | 0.10 | 0.03 | 4.0 / 7.5 | 0.00 | 0.20 | 0.24 |
| Random forest | B | 0.43 | **0.19** ± 0.00 | 0.15 | 0.25 | 0.12 | 0.45 | 12.5 / 7.5 | 0.17 | 0.25 | 0.24 |
| XGBoost | B | 0.44 | **0.47** ± 0.00 | 0.37 | 0.65 | 0.16 | 0.28 | 13.0 / 7.5 | 0.00 | 0.23 | 0.19 |
| Our MLP (PyTorch) | B | 0.46 | **0.32** ± 0.00 | 0.25 | 0.45 | 0.15 | 0.41 | 15.0 / 7.5 | 0.00 | 0.30 | 0.24 |
| XGBoost - without missing-signal copies | A | 0.50 | **0.29** ± 0.00 | 0.35 | 0.25 | 0.33 | 0.13 | 5.5 / 7.5 | 0.17 | 0.24 | 0.24 |
| XGBoost - without neighbours (1 piece only) | A | 0.43 | **0.27** ± 0.00 | 0.20 | 0.40 | 0.12 | 0.83 | 18.0 / 7.5 | 0.00 | 0.01 | 0.15 |

### Robustness: videos with and without chat / faces (test moment F1)

| Model | Set | Chat videos | No-chat videos | Chat videos, chat hidden | Face videos | No-face videos |
|---|---|---|---|---|---|---|
| Random scores | - | 0.30 | 0.27 | 0.30 | 0.30 | 0.27 |
| Loudest pieces (no AI) | - | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Logistic regression | A | 0.20 | 0.40 | 0.14 | 0.20 | 0.40 |
| Random forest | A | 0.32 | 0.40 | 0.32 | 0.32 | 0.40 |
| XGBoost | A | 0.12 | 0.62 | 0.12 | 0.12 | 0.62 |
| Our MLP (PyTorch) | A | 0.36 | 0.40 | 0.39 | 0.36 | 0.40 |
| Logistic regression | B | 0.29 | 0.44 | 0.37 | 0.29 | 0.44 |
| Random forest | B | 0.24 | 0.13 | 0.39 | 0.24 | 0.13 |
| XGBoost | B | 0.52 | 0.43 | 0.53 | 0.52 | 0.43 |
| Our MLP (PyTorch) | B | 0.36 | 0.29 | 0.46 | 0.36 | 0.29 |
| XGBoost - without missing-signal copies | A | 0.33 | 0.25 | 0.36 | 0.33 | 0.25 |
| XGBoost - without neighbours (1 piece only) | A | 0.25 | 0.29 | 0.25 | 0.25 | 0.29 |

* **Moment precision** = share of our clips that contain a real moment (are our Shorts good?). **Moment recall** = share of real moments that one of our clips contains (did we find them all?). **Moment F1** combines both. A real moment = neighbouring label-1 pieces; our moments = neighbouring pieces above the model's threshold (tuned on validation).
* **Piece precision / recall**: the same per 10-second piece (classic classification view).
* **Clips / real moments**: how many clips the model made per video vs how many real moments there were.
* **Top-3 recall**: of the 3 highest replay peaks, how many our 3 best clips contain. **ρ**: Spearman correlation of score and replay curve. **AP@15**: ranking quality of the real top-15% pieces.
* **Val score** = (validation moment F1 + validation AP@15) / 2, used to pick the winner. 'Chat hidden' = chat videos tested again with their chat removed.

## Best model

**XGBoost with feature set A** (sound + text + chat), setting 3, threshold 0.48.

* Chosen on **validation** videos: F1 = 0.80, AP@15 = 0.18, score = 0.49 - the highest of all models. Test videos were not used for this choice.
* On the unseen **test** videos: F1 = 0.37 ± 0.00 (precision 0.29, recall 0.50); it made 16.0 clips per video for 7.5 real moments.
* vs runner-up (Our MLP (PyTorch), set B): F1 difference +0.04, 95% interval [-0.25, +0.33] (not clearly different - say this honestly).
* vs loudest-pieces rule: +0.37, 95% interval [+0.12, +0.62].
* Effect of adding face & movement (same model, set B minus set A): +0.11, 95% interval [-0.19, +0.40].
* Videos without chat: F1 = 0.62 (with chat: 0.12; chat videos with chat hidden: 0.12). A small drop is expected; a collapse would mean the model treats 'no chat' as 'boring'.

**What happens when one signal is missing** (winner, test F1):

| Input | F1 |
|---|---|
| nothing hidden | 0.37 |
| sound hidden | 0.00 |
| text hidden | 0.39 |
| chat hidden | 0.37 |

## Plots

![plot_test_f1.png](plot_test_f1.png)
![plot_mlp_training_A.png](plot_mlp_training_A.png)
![plot_mlp_training_B.png](plot_mlp_training_B.png)
![plot_signal_removal.png](plot_signal_removal.png)
![plot_example_video.png](plot_example_video.png)
