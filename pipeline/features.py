"""
Feature extraction - turns one video into a table with one row per 10-second piece.

This file is used by BOTH build_dataset.py (training data) and clip.py (the app),
so a new video is always described exactly like the training videos.

Columns (see config.py):
  sound  : loud, loud_jump, pitch, silence, sharp                    (librosa, our code)
  text   : words_ps, laughs, excl                                     (faster-whisper, reused)
  chat   : chat, chat_laughs, has_chat                                (yt-dlp chat replay, our code)
  visual : smile, mouth_open, surprise, face_visible, head_move,      (MediaPipe face model, reused)
           motion, scene_cuts                                         (OpenCV / numpy, our code)

`extract_raw` returns RAW values. `normalise` turns them into "how unusual for THIS video"
and is called right before a model sees the data (training and app alike).
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from config import (PIECE_SEC, SAMPLE_FPS, FRAME_WIDTH, MIN_CHAT_MESSAGES, FACE_MODEL,
                    SOUND, TEXT, CHAT, VISUAL, FLAGS, COUNTS, FACE_EXPRESSION, GROUPS, CONTEXT)

LAUGH_RE = re.compile(
    r"(?:[хx][аa]){2,}|(?:а?х[аa]х)|(?:ha){2,}|(?:he){2,}|(?:хе){2,}|(?:хи){2,}|ахах|орну|ору|лол|"
    r"\blol\b|lmao|rofl|kek|kekw|lul|😂|🤣|😆|:joy:|face_with_tears_of_joy|rolling_on_the_floor|"
    r"\[?laugh|\(?смех|kulgi|\){2,}", re.IGNORECASE)


# ------------------------------------------------------------------ helpers
def probe(path):
    """Duration (s), video width/height (0 if audio only)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    duration = float(info["format"]["duration"])
    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video" and s.get("width")]
    astreams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    w, h = (vstreams[0]["width"], vstreams[0]["height"]) if vstreams else (0, 0)
    return duration, w, h, bool(astreams)


def extract_audio(video_path, wav_path):
    wav_path = Path(wav_path)
    if not wav_path.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1",
                        "-ar", "16000", str(wav_path)], check=True)
    return wav_path


def piece_index(times, n_pieces):
    return np.clip((np.asarray(times) // PIECE_SEC).astype(int), 0, n_pieces - 1)


# ------------------------------------------------------------------ sound (5)
def sound_features(wav_path, n_pieces):
    import librosa
    sr, hop = 16000, 512
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    # pass 1: frame-level measurements in 60-second chunks (keeps memory low on long videos)
    R, C, F, T = [], [], [], []
    chunk = 6 * PIECE_SEC * sr
    for c0 in range(0, len(y), chunk):
        seg = y[c0: c0 + chunk]
        if len(seg) < 2048:
            continue
        rms = librosa.feature.rms(y=seg, frame_length=1024, hop_length=hop)[0]
        cent = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=1024, hop_length=hop)[0]
        f0 = librosa.yin(seg, fmin=70, fmax=400, sr=sr, frame_length=2048, hop_length=hop)
        m = min(len(rms), len(cent), len(f0))
        R.append(rms[:m]); C.append(cent[:m]); F.append(f0[:m])
        T.append(c0 / sr + librosa.frames_to_time(np.arange(m), sr=sr, hop_length=hop))
    rms, cent, f0, t = (np.concatenate(a) for a in (R, C, F, T))
    # pass 2: summarise per piece. "Silence" = 35 dB below the loud parts of THIS video
    silence_thr = (np.percentile(rms, 99) + 1e-9) * 10 ** (-35 / 20)
    db = 20 * np.log10(rms + 1e-6)
    voiced = rms > silence_thr
    p = piece_index(t, n_pieces)
    rows = {k: np.zeros(n_pieces) for k in ("loud", "pitch", "silence", "sharp")}
    for q in np.unique(p):
        sel = p == q
        v = sel & voiced
        rows["loud"][q] = db[sel].mean()
        rows["silence"][q] = 1 - v.sum() / sel.sum()
        rows["pitch"][q] = f0[v].std() if v.sum() >= 5 else 0.0
        rows["sharp"][q] = cent[v].mean() if v.sum() >= 5 else 0.0
    df = pd.DataFrame(rows)
    df["loud_jump"] = df.loud.diff().fillna(0)
    return df[SOUND]


# ------------------------------------------------------------------ text (3)
def transcribe(wav_path, cache_path, model_size="small", language=None):
    """Whisper with word timestamps. Cached: a video is only transcribed once."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return json.load(open(cache_path, encoding="utf-8"))
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(wav_path), word_timestamps=True, vad_filter=True, language=language)
    out = {"language": info.language, "segments": []}
    for s in segments:
        out["segments"].append({"start": s.start, "end": s.end, "text": s.text.strip(),
                                "words": [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])]})
    json.dump(out, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def text_features(transcript, n_pieces):
    words = np.zeros(n_pieces)
    laughs = np.zeros(n_pieces)
    excl = np.zeros(n_pieces)
    for seg in transcript["segments"]:
        for w in seg.get("words") or []:
            q = piece_index([(w["start"] + w["end"]) / 2], n_pieces)[0]
            words[q] += 1
            laughs[q] += bool(LAUGH_RE.search(w["word"]))
            excl[q] += w["word"].count("!") + w["word"].count("?")
    return pd.DataFrame({"words_ps": words / PIECE_SEC, "laughs": laughs, "excl": excl})[TEXT]


# ------------------------------------------------------------------ chat (2 + flag)
def parse_chat(path):
    """Returns a list of (time_sec, author, text).
    Supports yt-dlp's live_chat.json (one JSON object per line) and a simple CSV
    with columns time_sec, author, text (e.g. exported Twitch chat)."""
    path = Path(path)
    msgs = []
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        return list(zip(df.time_sec.astype(float), df.get("author", [""] * len(df)), df.text.astype(str)))
    for line in open(path, encoding="utf-8"):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        replay = obj.get("replayChatItemAction", {})
        t = float(replay.get("videoOffsetTimeMsec", obj.get("videoOffsetTimeMsec", -1))) / 1000
        if t < 0:
            continue
        for act in replay.get("actions", []):
            item = act.get("addChatItemAction", {}).get("item", {})
            r = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer")
            if not r:
                continue
            parts = []
            for run in r.get("message", {}).get("runs", []):
                if "text" in run:
                    parts.append(run["text"])
                elif "emoji" in run:
                    e = run["emoji"]
                    parts.append((e.get("shortcuts") or [e.get("emojiId", "")])[0])
            msgs.append((t, r.get("authorName", {}).get("simpleText", ""), " ".join(parts)))
    return msgs


def chat_features(chat_path, n_pieces):
    empty = pd.DataFrame({"chat": np.zeros(n_pieces), "chat_laughs": np.zeros(n_pieces),
                          "has_chat": np.zeros(n_pieces)})
    if not chat_path or not Path(chat_path).exists():
        return empty
    msgs = parse_chat(chat_path)
    # cleaning: drop bots (name contains "bot") and authors spamming the same text 5+ times
    df = pd.DataFrame(msgs, columns=["t", "author", "text"])
    if df.empty:
        return empty
    df = df[~df.author.str.contains("bot", case=False, na=False)]
    repeats = df.groupby(["author", "text"]).t.transform("count")
    df = df[(repeats < 5) | (df.author == "")]
    if len(df) < MIN_CHAT_MESSAGES:
        return empty
    p = piece_index(df.t.to_numpy(), n_pieces)
    counts = np.bincount(p, minlength=n_pieces).astype(float)
    laughs = np.bincount(p, weights=df.text.str.contains(LAUGH_RE).to_numpy(float), minlength=n_pieces)
    return pd.DataFrame({"chat": counts / (counts.mean() + 1e-9), "chat_laughs": laughs,
                         "has_chat": np.ones(n_pieces)})


# ------------------------------------------------------------------ visual (7)
def _frames(video_path, w, h, start_sec=0, end_sec=None):
    """Yields (time_sec, BGR frame) at SAMPLE_FPS, shrunk to FRAME_WIDTH, decoded by ffmpeg."""
    W = FRAME_WIDTH
    H = int(round(h * W / w / 2) * 2)
    cut = ["-ss", f"{start_sec:.2f}"] + (["-to", f"{end_sec:.2f}"] if end_sec is not None else [])
    cmd = ["ffmpeg", "-v", "error", *cut, "-i", str(video_path), "-vf", f"fps={SAMPLE_FPS},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size, k = W * H * 3, 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield start_sec + k / SAMPLE_FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        k += 1
    proc.wait()


_WARNED = []


def _face_landmarker():
    if not FACE_MODEL.exists():
        if not _WARNED:
            print(f"   ! {FACE_MODEL} not found -> face numbers set to 0 (see README, step 0)")
            _WARNED.append(1)
        return None
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
                                        output_face_blendshapes=True, num_faces=2)
    return mp, vision.FaceLandmarker.create_from_options(opts)


def visual_features(video_path, n_pieces, start_sec=0, end_sec=None, faces_only=False):
    """Face expression + movement per piece. Also returns face centre positions
    (time, x from 0 to 1) that clip.py uses to crop the Shorts around the face."""
    import cv2
    duration, w, h, _ = probe(video_path)
    cols = {c: np.zeros(n_pieces) for c in VISUAL}
    face_track = []
    if w == 0:                                     # audio-only file: no picture, all zeros
        return pd.DataFrame(cols)[VISUAL], face_track
    fl = _face_landmarker()
    per_piece = {c: [[] for _ in range(n_pieces)] for c in ("smile", "mouth_open", "surprise", "face",
                                                            "head_move", "motion", "cut")}
    prev_gray = prev_hist = prev_face = None
    for t, frame in _frames(video_path, w, h, start_sec, end_sec):
        q = piece_index([t], n_pieces)[0]
        if not faces_only:
            small = cv2.cvtColor(cv2.resize(frame, (160, int(160 * frame.shape[0] / frame.shape[1]))),
                                 cv2.COLOR_BGR2GRAY).astype(np.float32)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_gray is not None:
                per_piece["motion"][q].append(float(np.abs(small - prev_gray).mean() / 255))
                per_piece["cut"][q].append(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < 0.5))
            prev_gray, prev_hist = small, hist
        if fl is None:
            continue
        mp, lm = fl
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if not res.face_landmarks:
            per_piece["face"][q].append(0.0)
            prev_face = None
            continue
        smile = mouth = surprise = 0.0
        for shapes in res.face_blendshapes:          # up to 2 faces: keep the strongest reaction
            s = {b.category_name: b.score for b in shapes}
            smile = max(smile, (s.get("mouthSmileLeft", 0) + s.get("mouthSmileRight", 0)) / 2)
            mouth = max(mouth, s.get("jawOpen", 0))
            surprise = max(surprise, (s.get("browInnerUp", 0) + (s.get("eyeWideLeft", 0) + s.get("eyeWideRight", 0)) / 2) / 2)
        biggest = max(res.face_landmarks, key=lambda L: (max(p.x for p in L) - min(p.x for p in L)))
        xs, ys = np.array([p.x for p in biggest]), np.array([p.y for p in biggest])
        centre, size = np.array([xs.mean(), ys.mean()]), xs.max() - xs.min() + 1e-6
        face_track.append((t, float(centre[0])))
        per_piece["face"][q].append(1.0)
        per_piece["smile"][q].append(smile)
        per_piece["mouth_open"][q].append(mouth)
        per_piece["surprise"][q].append(surprise)
        if prev_face is not None:
            per_piece["head_move"][q].append(float(np.linalg.norm(centre - prev_face) / size))
        prev_face = centre
    for q in range(n_pieces):
        cols["smile"][q] = max(per_piece["smile"][q], default=0)
        cols["mouth_open"][q] = max(per_piece["mouth_open"][q], default=0)
        cols["surprise"][q] = max(per_piece["surprise"][q], default=0)
        cols["face_visible"][q] = np.mean(per_piece["face"][q]) if per_piece["face"][q] else 0
        cols["head_move"][q] = np.mean(per_piece["head_move"][q]) if per_piece["head_move"][q] else 0
        cols["motion"][q] = np.mean(per_piece["motion"][q]) if per_piece["motion"][q] else 0
        cols["scene_cuts"][q] = np.sum(per_piece["cut"][q])
    return pd.DataFrame(cols)[VISUAL], face_track


# ------------------------------------------------------------------ everything for one video
def extract_raw(video_path, wav_path, transcript_path, chat_path=None, with_visual=True,
                whisper_model="small", language=None, log=print):
    duration, w, h, has_audio = probe(video_path)
    if not has_audio:
        raise ValueError("this file has no audio track")
    n = int(duration // PIECE_SEC)
    if n < 6:
        raise ValueError("video is shorter than 1 minute")
    log(f"   sound ({n} pieces)...")
    wav = extract_audio(video_path, wav_path)
    parts = [sound_features(wav, n)]
    log("   speech to text (Whisper)...")
    transcript = transcribe(wav, transcript_path, whisper_model, language)
    parts.append(text_features(transcript, n))
    log("   chat..." if chat_path else "   chat: none")
    parts.append(chat_features(chat_path, n))
    face_track = []
    if with_visual:
        log("   faces and movement...")
        vis, face_track = visual_features(video_path, n)
        parts.append(vis)
    else:
        parts.append(pd.DataFrame({c: np.zeros(n) for c in VISUAL}))
    raw = pd.concat(parts, axis=1)
    raw.insert(0, "piece", np.arange(n))
    return raw, transcript, face_track


# ------------------------------------------------------------------ normalise + window
def normalise(raw, columns, hide=()):
    """Raw values -> 'how unusual for THIS video' (z-scores), the same way for training and the app.

    hide: groups to remove, e.g. ("chat",). A hidden group looks exactly like a video that never had it,
          which is how training copies teach the models that 'no chat' does not mean 'boring'.
    """
    df = raw.copy()
    for g in hide:
        for c in GROUPS[g]:
            df[c] = 0.0
    out = pd.DataFrame(index=df.index)
    face_ok = df["face_visible"].to_numpy() > 0.3 if "face_visible" in df else np.zeros(len(df), bool)
    for c in columns:
        x = df[c].to_numpy(float)
        if c in FLAGS:
            out[c] = x
            continue
        if c in COUNTS:
            x = np.log1p(np.clip(x, 0, None))
        valid = face_ok if c in FACE_EXPRESSION else np.ones(len(x), bool)
        if c in CHAT and df["has_chat"].max() == 0:
            valid = np.zeros(len(x), bool)
        if valid.sum() >= 5 and x[valid].std() > 1e-8:
            z = (x - x[valid].mean()) / x[valid].std()
            z[~valid] = 0.0                        # missing = "normal", never "boring"
        else:
            z = np.zeros(len(x))
        out[c] = np.clip(z, -5, 5)
    return out[columns].to_numpy(np.float32)


def add_context(X, context=CONTEXT):
    """(pieces, f) -> (pieces, f * (2*context+1)): each row gets its neighbours before and after."""
    if context == 0:
        return X
    p = np.pad(X, ((context, context), (0, 0)), mode="edge")
    return np.hstack([p[k: k + len(X)] for k in range(2 * context + 1)])
