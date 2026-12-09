# Can the AI Clipper results be improved? Labels, scoring, approach (2026-12-06)

Data: 379 videos, 10-second pieces. Labels: top 10% of heatmap values within each video = 1; video start and end are ignored (-1).
Test set: 38 videos (split.csv). Model: XGBoost. Scripts on the GPU: `/workspace/research/exp2.py`, results in `/workspace/research/results2.json`.

Metrics on the test set:
- **hit@3**: what share of the model's top 3 pieces per video are real highlights. This is what the clipper actually does.
- **near@3**: the same, but within ±10 s.
- **Spearman**: correlation of the model's score with the heatmap inside each video.

| Variant | PR-AUC | hit@3 | near@3 | Spearman |
|---|---|---|---|---|
| Random | 0.099 | 0.079 | 0.167 | 0.00 |
| Loudness only | 0.112 | 0.184 | 0.246 | 0.02 |
| Position in the video only | 0.121 | 0.132 | 0.175 | 0.18 |
| A1 current label, raw features | 0.129 | 0.228 | 0.298 | 0.20 |
| **A2 current label, per-video z-score + context ±2** | **0.169** | **0.263** | 0.307 | 0.29 |
| A3 same as A2, without position | 0.152 | 0.158 | 0.193 | 0.21 |
| B1 label = top 5% | 0.159 | 0.237 | 0.298 | 0.25 |
| B2 label = top 20% | 0.160 | 0.246 | 0.316 | 0.30 |
| B3 regression on heatmap rank | 0.168 | 0.211 | 0.263 | 0.32 |
| B4 regression on z(heat) | 0.169 | 0.219 | 0.298 | 0.32 |
| C1 learning-to-rank per video | 0.155 | 0.254 | **0.342** | 0.26 |

Caveat: with 38 test videos, differences under about 0.05 in hit@3 are noise.

## Conclusions
1. **The labeling is not broken.** The ignored pieces sit at the start (39%) and end (35%) of videos, so the rewatch-at-start effect is correctly removed. Other label definitions (5%, 20%, regression, ranking) give no clear gain.
2. **Changing the model type or loss does not help.** LR, SVM, XGB, MLP and ranking all land at about the same level.
3. **The bottleneck is the features.** There are only 18 shallow signals (loudness, pitch, words per second, laughs, chat rate, smile, motion, scene cuts...). Feature importance is spread evenly at about 6% each, so no single signal is strong.
4. **Already measurable gains:** per-video normalization plus context ±2 (A1 → A2: PR-AUC 0.129 → 0.169) and position in the video (A3 → A2: hit@3 0.158 → 0.263).
5. The model already picks a real highlight in its top 3 about 3.3× more often than random (0.263 vs 0.079).

## When the scores will improve (what to do)
- **Content features instead of shallow ones:**
  - text embeddings from the Whisper transcripts (what is said: jokes, punchlines, key moments);
  - audio embeddings (audio events: screaming, laughter, music; e.g. CLAP / PANNs);
  - visual embeddings (CLIP on frames);
  - the text of chat messages, not just their count.
- **A sequence model over those embeddings** (a transformer or GRU along the video), because context and position already give the biggest gains.
- **Score by hit@3 / near@3 per video**, not by PR-AUC over all pieces, because that's how the clipper works.
- More videos help only after the features improve: 260 → 380 videos changed almost nothing.
