# AI Clipper — find all the most-rewatched moments of a long video and cut them into Shorts

The model predicts **every** moment of a long video (podcast, stream, interview) that viewers are likely to rewatch, and the app turns **each** of them into a vertical Short with subtitles. A calm video may give 1–2 Shorts and a lively one 8 or more.

| Part | How |
|---|---|
| **Label** (correct answer) | YouTube's *Most replayed* graph. In every video, the top 10% most-rewatched 10-second pieces = highlight (1), the rest = 0. Intro, end and sponsor segments are ignored |
| **Input** per piece | Sound (5 numbers), speech (3), chat (3), optional face & movement (7), plus the same for 2 pieces before and after |
| **Models compared** | **Our neural network (MLP, PyTorch)**, Logistic Regression, Random Forest, XGBoost, plus two non-AI baselines |
| **Feature sets** | **A** = sound + text + chat. **B** = A + face & movement |
| **From scores to Shorts** | Pieces whose score is above the model's **threshold** form moments, and each moment becomes one Short. The threshold is tuned on the validation videos |
| **Main metrics** | **Moment precision** (are our Shorts real moments?), **moment recall** (did we find all real moments?), **moment F1** (both together). Also per-piece precision and recall |

---

## Folder contents

| File | What it does | Built by us / reused |
|---|---|---|
| `config.py` | All settings (piece length, feature lists, clip lengths, paths) | us |
| `collect.py` | Step 1: downloads videos, heatmaps, chat and SponsorBlock segments with yt-dlp | us (uses yt-dlp) |
| `labels.py` | Step 2: heatmap → labels | us |
| `features.py` | Sound / speech / chat / face numbers per piece, normalisation, neighbours. **Shared by training and the app** | us (uses librosa, faster-whisper, MediaPipe, OpenCV) |
| `build_dataset.py` | Step 3: runs `features.py` on every video | us |
| `split.py` | Step 4: train / validation / test split by video and channel | us |
| `mlp.py` | **Our neural network** (MLP in PyTorch): architecture, weighted loss, training loop, self-test | us (uses PyTorch) |
| `metrics.py` | Moments, threshold tuning, precision / recall / F1, bootstrap | us |
| `train_compare.py` | Step 5: trains and compares all models, writes the report | us (uses scikit-learn, xgboost) |
| `clip.py` | Step 6: the app as a command: video in → Shorts of all moments out | us (uses ffmpeg) |
| `make_demo_data.py` | Made-up data, to test steps 4–5 before real data exists | us |

---

## Step 0 — Install (once)

1. **Python 3.10–3.12.** Create a virtual environment in the project folder:
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **ffmpeg**:
   - Windows: `winget install ffmpeg`, then open a new terminal
   - macOS: `brew install ffmpeg`
   - Ubuntu: `sudo apt install ffmpeg`

   Check with `ffmpeg -version`.
3. **Face model**, needed for set B:
   ```bash
   curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
   ```
   Without it, face numbers are 0 and a warning is printed, which makes set B meaningless.
4. **Whisper** downloads its model automatically on the first run, so you need internet once.
5. Check that PyTorch and our network work:
   ```bash
   python mlp.py
   # PyTorch 2.x: network with 2817 weights
   # self-test: loss 1.374 -> 0.186, balanced accuracy 0.94  (PASS)
   ```
   PyTorch is a large download (the default Windows/macOS install is CPU-only and fine: the network is small).

---

## Step 0.5 — Dry run with made-up data (about 2 minutes)

macOS / Linux:
```bash
CLIPPER_DATA=demo_data python make_demo_data.py --videos 120
CLIPPER_DATA=demo_data python split.py
CLIPPER_DATA=demo_data CLIPPER_RESULTS=demo_results python train_compare.py --quick
```
Windows PowerShell:
```powershell
$env:CLIPPER_DATA="demo_data"; $env:CLIPPER_RESULTS="demo_results"
python make_demo_data.py --videos 120
python split.py
python train_compare.py --quick
Remove-Item Env:CLIPPER_DATA, Env:CLIPPER_RESULTS      # back to the real folders afterwards
```
Open `demo_results/report.md`. **The numbers are fake.** They only prove that the code runs.

---

## Step 1 — Collect videos

1. Put YouTube links in `data/urls.txt`, one per line. Aim for **150–200 links** to end up with about 100 usable videos.
   - Podcasts, interviews, talk / gaming streams, 20–90 min, **100k+ views** (otherwise there's no Most replayed graph)
   - **Mix**: about half past livestreams (with chat) and half normal uploads (no chat)
   - Max about 5 videos per channel
2. Check which links have a heatmap (fast, no video download): `python collect.py --meta-only`
3. Download everything: `python collect.py` (you can stop and restart it)

**Output:** `data/meta/<id>.json` (heatmap and SponsorBlock segments), `data/raw/<id>.mp4`, `data/raw/<id>.live_chat.json` (streams only), and `data/collection_log.csv` (one row per link, with its status, for your dataset slide).

---

## Step 2 — Labels

```bash
python labels.py
# labels for 104 videos: 30,100 pieces used, 3,010 highlights (10.0%), 1,150 pieces ignored (start/end/sponsor)
```
For every video, `data/labels/<id>.csv` has columns `piece, start_sec, end_sec, heat, label`:

| label | meaning |
|---|---|
| **1** | one of the **10% most-rewatched pieces of this video** (exactly 10%, chosen by rank) |
| **0** | normal piece |
| **-1** | ignored: first / last 2% of the video, and pieces inside SponsorBlock sponsor / intro / outro segments |

A **real moment** = neighbouring label-1 pieces (gaps of up to 20 s are joined). Their number differs per video. That's what the model must find.

**Recommended experiment:** `python labels.py --min-heat 0.5` = top 10% **and** replay value ≥ 0.5. Calm videos with one spike then don't get ordinary pieces marked as highlights. Also try `--top 0.05` / `--top 0.20`. After changing labels, rerun steps 4–5 (features are cached, so this is quick).

---

## Step 3 — Features (slowest step)

```bash
python build_dataset.py --only VIDEO_ID       # test one video first and time it
python build_dataset.py                       # all videos (Whisper "small")
python build_dataset.py --whisper-model base  # faster, slightly worse text
python build_dataset.py --language ru         # if all videos are in one language
```
**Output:** `data/features/<id>.csv` (one row per 10-second piece, 18 raw numbers). Transcripts are cached in `data/transcripts/`. You can restart at any time, because finished videos are skipped. Whisper takes several minutes per video on a laptop CPU, so plan to run it overnight or split the videos between laptops.

---

## Step 4 — Split

```bash
python split.py
```
Creates `data/split.csv` (70% train / 15% validation / 15% test), split by **whole video** and **channel**, with chat and no-chat videos in every part. Run it **once** and keep the file.

---

## Step 5 — Train and compare all models

```bash
python train_compare.py --quick     # first: about 1-2 min sanity check, 1 seed
python train_compare.py             # final: 3 seeds per model (about 5-15 min)
```

### What it does
1. **Inputs:** 18 numbers per piece (set B) or 11 (set A), plus 2 neighbours on each side → 90 or 55 inputs.
2. **Missing chat or faces doesn't mean "boring":**
   - `has_chat` / `face_visible` say whether the signal exists
   - a missing signal is set to "normal for this video" (0), not "very low"
   - **training copies**: every training video with chat is added again with chat hidden, and every video with a face again with faces hidden
3. **Training:** all models get the same rows, the same videos and the same weighting (highlights count ~9× because they are only 10%).
4. **Threshold per model:** on the validation videos, try 40 thresholds and keep the one with the best average moment F1. It's saved with the model and used by `clip.py`.
5. **Winner:** highest validation score = (moment F1 + AP@15) / 2. The **test videos are used only for the final numbers**.
6. **Extra checks:** results split into chat / no-chat videos, chat videos with chat hidden, face / no-face videos; ablations of the winner (no training copies, no neighbours); 95% bootstrap intervals for winner − runner-up, winner − loudest rule, and set B − set A.

### Metrics (all averaged over test videos)

| Metric | Question it answers | Example |
|---|---|---|
| **Moment precision** | Of the Shorts we made, how many contain a real moment? | 4 of our 5 Shorts are real → 0.80 |
| **Moment recall** | Of the real moments, how many did we find? | we found 4 of 6 real moments → 0.67 |
| **Moment F1** (main) | Both together: 2·P·R / (P + R) | 0.73 |
| Piece precision / recall | The same for every 10-second piece (classic classification view) | |
| Clips / real moments | Does the model make about the right number of Shorts? | 4.8 / 5.1 |
| Top-3 recall | Of the 3 highest replay peaks, how many do our 3 best clips contain? | |
| Spearman ρ, AP@15 | Ranking quality of the score curve, independent of the threshold | |

A Short counts as correct if its time range overlaps a real moment.

### Output in `results/`

| File | What it is |
|---|---|
| `report.md` | **Main result**: dataset, comparison table with precision / recall / F1, best model with supporting statistics, robustness tables |
| `comparison.csv` | All numbers |
| `plot_test_f1.png` | Moment F1 of every model, set A vs set B |
| `plot_mlp_training_A.png`, `_B.png` | Training vs validation loss of our MLP, best epoch marked |
| `plot_signal_removal.png` | Moment F1 when sound / text / chat / face is removed |
| `plot_example_video.png` | One test video: score, threshold, Shorts found vs real moments |
| `best_model.pkl` | Overall winner, with its threshold (used by `clip.py`) |
| `best_model_A.pkl`, `best_model_B.pkl` | Best model per feature set |

### How to read `report.md`
- **Best model:** the ✔ row (chosen on validation). Quote its test moment F1, precision and recall.
- **Precision vs recall:** high precision + low recall = too careful (few, safe Shorts); the opposite = too many Shorts. Lowering the threshold in `clip.py` trades precision for recall.
- **Face & movement:** look at the "set B minus set A" interval. If it's above 0, B is better; if it includes 0, say "no clear improvement".
- **No-chat videos:** compare F1 on chat, no-chat and chat-hidden videos. A small drop is fine; a collapse would mean "no chat = boring".

---

## Step 6 — Make Shorts from any video

```bash
python clip.py --input my_podcast.mp4                                 # all moments above the threshold
python clip.py --input stream.mp4 --chat stream.live_chat.json
python clip.py --url https://www.youtube.com/watch?v=VIDEO_ID         # downloads video + chat
python clip.py --input video.mp4 --threshold 0.6                      # lower = more Shorts, higher = fewer
python clip.py --input video.mp4 --max-clips 5                        # at most the 5 best
python clip.py --input video.mp4 --k 3                                # old mode: exactly the top 3
python clip.py --input video.mp4 --model results/best_model_A.pkl --language ru
```
**Output** in `outputs/<video name>/`:

| File | What it is |
|---|---|
| `short_01_12m40s.mp4` … | One vertical 1080×1920 Short per moment, best first (the time is the moment's peak), subtitles burned in |
| `short_01_12m40s.srt` … | Subtitles as separate files |
| `clips.json` | Rank, start, end, score and text of every Short, plus the threshold used |
| `scores.csv` | Score of every 10-second piece and whether it is above the threshold |
| `score_plot.png` | Score over the whole video, threshold line, Shorts shaded |

How it works: same feature code as training → score per piece → smoothing → every run of pieces above the threshold = one moment → clip from 25 s before to 20 s after the moment (max 60 s), moved to the nearest sentence break → overlapping clips are trimmed → crop 9:16 around the face → subtitles.
The video's own replay graph and comments are **never** used here, because a new video doesn't have them.

Input checks with clear error messages: file not found, not a video, no audio, no picture, shorter than 3 minutes. If nothing reaches the threshold, the single best moment is made and you are told to try a lower `--threshold`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg: command not found` | Install ffmpeg (step 0) and open a new terminal |
| `face_landmarker.task not found` | Download it (step 0.3). Set B needs it |
| Whisper error on first run | Needs internet once to download the model |
| `SponsorBlock not available` | Harmless: those videos just keep their sponsor pieces |
| `collect.py` errors on many videos | `pip install -U yt-dlp` |
| `skip_no_heatmap` for most links | Choose more popular videos (100k+ views) |
| Too many / too few Shorts | Use `--threshold` (or `--max-clips`) in `clip.py` |
| Training very slow | Use `--quick` while testing. Random Forest is the slowest part |
| Subtitles missing | Your ffmpeg lacks libass. Use `--no-subtitles`; the `.srt` files are still written |

---

## What to disclose as reused (guidelines, section 02)
PyTorch (neural-network library), yt-dlp (download, SponsorBlock lookup), ffmpeg (cutting), librosa (audio functions), faster-whisper (speech → text), MediaPipe Face Landmarker (face expression scores), OpenCV, scikit-learn (Logistic Regression, Random Forest, metrics), XGBoost.
**Built by us:** dataset and label rules, all 18 features and their normalisation, missing-signal handling, context window, **the MLP: its architecture, input design, weighted loss, training loop with early stopping**, threshold tuning, moment detection, evaluation and the app.
