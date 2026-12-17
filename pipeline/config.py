"""Shared settings. Every script imports from here, so training and the app always agree."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# you can point the scripts at another data / results folder, e.g. for the demo data:
#   CLIPPER_DATA=demo_data CLIPPER_RESULTS=demo_results python train_compare.py
DATA = Path(os.environ.get("CLIPPER_DATA", ROOT / "data")).resolve()
META_DIR = DATA / "meta"            # <id>.json  : title, channel, duration, heatmap
RAW_DIR = DATA / "raw"              # <id>.mp4, <id>.live_chat.json
AUDIO_DIR = DATA / "audio"          # <id>.wav   : 16 kHz mono, made from the video
TRANSCRIPT_DIR = DATA / "transcripts"   # <id>.json : Whisper words with timestamps
LABEL_DIR = DATA / "labels"         # <id>.csv   : piece, start_sec, end_sec, heat, label
FEATURE_DIR = DATA / "features"     # <id>.csv   : raw (not normalised) features per piece
SPLIT_FILE = DATA / "split.csv"     # video_id, split (train / val / test)
RESULTS_DIR = Path(os.environ.get("CLIPPER_RESULTS", ROOT / "results")).resolve()   # tables, plots, trained models
MODELS_DIR = ROOT / "models"                       # downloaded helper models
FACE_MODEL = MODELS_DIR / "face_landmarker.task"   # MediaPipe model file (downloaded once)
BEST_MODEL = RESULTS_DIR / "best_model.pkl"        # written by train_compare.py, used by clip.py

# YouTube often blocks cloud servers. Put an exported cookies file at ./cookies.txt
# (or set YTDLP_COOKIES=path). NEVER commit this file to GitHub.
YTDLP_COOKIES = Path(os.environ.get("YTDLP_COOKIES", ROOT / "cookies.txt"))


def ytdlp_opts(**opts):
    """yt-dlp options + the cookies file, if there is one."""
    if YTDLP_COOKIES.exists():
        opts["cookiefile"] = str(YTDLP_COOKIES)
    return opts

# ---- pieces and labels
PIECE_SEC = 10          # one piece = 10 seconds
TOP_SHARE = 0.10        # top 10% of pieces in each video = highlight (label 1)
TRIM_SHARE = 0.02       # ignore first / last 2% of pieces (intro spike, end screen)
MIN_MINUTES, MAX_MINUTES = 10, 120   # videos outside this length are skipped

# ---- model input
CONTEXT = 2             # look at 2 pieces before and 2 after (window of 5)

# ---- finding moments (used by BOTH evaluation and the app)
# A "moment" = a run of neighbouring pieces whose score is above the model's threshold.
# The threshold is tuned on the validation videos for every model (train_compare.py).
MERGE_GAP_PIECES = 2    # two runs separated by <= 2 quiet pieces (20 s) are one moment
MAX_CLIPS = 15          # safety cap for the app (change with --max-clips)
TOP_K = 3               # only for the extra "top-3" metric and clip.py --k
MIN_GAP_SEC = 120       # top-3 mode only: picked moments at least 2 minutes apart
CLIP_BEFORE_SEC = 25    # a clip starts 25 s before the moment (the setup)
CLIP_AFTER_SEC = 20     # and ends 20 s after it (the reaction)
MIN_CLIP_SEC, MAX_CLIP_SEC = 20, 60

# ---- feature extraction
SAMPLE_FPS = 2          # frames per second analysed for face / movement
FRAME_WIDTH = 480       # frames are shrunk to this width before analysis
MIN_CHAT_MESSAGES = 50  # fewer messages than this = treat the video as "no chat"

# ---- feature groups (the order matters: models are trained on this order)
SOUND = ["loud", "loud_jump", "pitch", "silence", "sharp"]
TEXT = ["words_ps", "laughs", "excl"]
CHAT = ["chat", "chat_laughs", "has_chat"]
VISUAL = ["smile", "mouth_open", "surprise", "face_visible", "head_move", "motion", "scene_cuts"]

FEATURE_SETS = {
    "A": SOUND + TEXT + CHAT,              # 11 numbers: sound + text + chat
    "B": SOUND + TEXT + CHAT + VISUAL,     # 18 numbers: + face and movement
}
GROUPS = {"sound": SOUND, "text": TEXT, "chat": CHAT, "visual": VISUAL}

FLAGS = ["has_chat", "face_visible"]                       # kept as they are (0..1)
COUNTS = ["laughs", "excl", "chat_laughs", "scene_cuts"]   # log(1+x) before normalising
FACE_EXPRESSION = ["smile", "mouth_open", "surprise", "head_move"]   # only valid when a face is seen

for d in (META_DIR, RAW_DIR, AUDIO_DIR, TRANSCRIPT_DIR, LABEL_DIR, FEATURE_DIR, RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)
