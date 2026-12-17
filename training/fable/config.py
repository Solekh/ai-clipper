"""Shared settings for the AI_FABLE training pipeline.

Everything that both training and reporting must agree on lives here. Paths can be
overridden with environment variables so the same code runs on this EC2 box, on a
Kaggle / Colab GPU notebook, or on a lab workstation:

    FABLE_DATA     folder that holds features/, labels/, meta/ (default: ../AI-project/data)
    FABLE_RESULTS  where runs are written (default: ./results)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DATA = Path(os.environ.get("FABLE_DATA", ROOT.parent / "AI-project" / "data")).resolve()
FEATURE_DIR = SOURCE_DATA / "features"
LABEL_DIR = SOURCE_DATA / "labels"
META_DIR = SOURCE_DATA / "meta"

DATA_DIR = ROOT / "data"                       # frozen artifacts owned by AI_FABLE
DATASET_FILE = DATA_DIR / "dataset.csv"        # one row per usable 10-second piece (all videos)
VIDEO_TABLE = DATA_DIR / "videos.csv"          # one row per video: channel, chat, faces, batch, split
SPLIT_FILE = DATA_DIR / "split.csv"            # append-only 80/10/10 video-level split
RESULTS_DIR = Path(os.environ.get("FABLE_RESULTS", ROOT / "results")).resolve()

# ---- pieces and labels (must match the labelling step in AI-project)
PIECE_SEC = 10
TOP_SHARE = 0.10            # 10 % most replayed pieces of each video are label 1
IGNORE_LABEL = -1           # intro / outro / sponsor pieces

# ---- split
SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
BATCH_SIZE_VIDEOS = 100     # the project plans to retrain after every 100 new videos
CV_FOLDS = 5                # grouped cross-validation over all videos (robust metrics)
INNER_VAL_SHARE = 0.15      # inside each CV training fold: videos held out for early stopping / threshold

# ---- moments (identical to AI-project/metrics.py so numbers are comparable)
CONTEXT = 2
MERGE_GAP_PIECES = 2
CLIP_BEFORE_SEC, CLIP_AFTER_SEC, MAX_CLIP_SEC = 25, 20, 60
TOP_K, MIN_GAP_SEC = 3, 120
SMOOTH_K = 3

# ---- feature groups (raw column names in the feature CSVs)
SOUND = ["loud", "loud_jump", "pitch", "silence", "sharp"]
TEXT = ["words_ps", "laughs", "excl"]
CHAT = ["chat", "chat_laughs", "has_chat"]
VISUAL = ["smile", "mouth_open", "surprise", "face_visible", "head_move", "motion", "scene_cuts"]
ALL_RAW = SOUND + TEXT + CHAT + VISUAL
GROUPS = {"sound": SOUND, "text": TEXT, "chat": CHAT, "visual": VISUAL}

FLAGS = ["has_chat", "face_visible"]
COUNTS = ["laughs", "excl", "chat_laughs", "scene_cuts"]
FACE_EXPRESSION = ["smile", "mouth_open", "surprise", "head_move"]

# ---- incremental feature-engineering stages. Each stage ADDS something to the previous one.
# train.py runs every model on every stage, so the report shows exactly which addition helped.
FEATURE_STAGES = {
    # name            : (raw groups,                          context, temporal)
    "S0_sound":          (["sound"],                            0, False),
    "S1_+text":          (["sound", "text"],                    0, False),
    "S2_+chat (set A)":  (["sound", "text", "chat"],            0, False),
    "S3_+visual (set B)": (["sound", "text", "chat", "visual"], 0, False),
    "S4_+context±2":     (["sound", "text", "chat", "visual"],  CONTEXT, False),
    "S5_+temporal":      (["sound", "text", "chat", "visual"],  CONTEXT, True),
}
DEFAULT_STAGES = list(FEATURE_STAGES)
FINAL_STAGE = "S5_+temporal"

for d in (DATA_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
