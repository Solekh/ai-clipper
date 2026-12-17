"""
The AI clipper - finds ALL the most-rewatched moments of a long video and cuts each into a Short.

How it decides: the model scores every 10-second piece; pieces above the model's threshold
(tuned on validation videos during training) form moments; every moment becomes one Short.
So a calm video may give 1-2 Shorts and a lively one 8+.

Usage:
  python clip.py --input path/to/video.mp4
  python clip.py --input stream.mp4 --chat stream.live_chat.json     # with chat replay
  python clip.py --url https://www.youtube.com/watch?v=VIDEO_ID       # downloads video + chat
  python clip.py --input video.mp4 --threshold 0.6                    # more Shorts (lower) / fewer (higher)
  python clip.py --input video.mp4 --max-clips 5                      # at most 5 (the best ones)
  python clip.py --input video.mp4 --k 3                              # old mode: exactly the top 3
  python clip.py --input video.mp4 --model results/best_model_A.pkl --language ru

Output (in ./outputs/<video name>/ unless --out is given):
  short_01_12m40s.mp4 ...   vertical 1080x1920 Shorts with burned-in subtitles, numbered best first
  short_01_12m40s.srt ...   the subtitles as separate files
  clips.json                start / end / score / text of every Short
  scores.csv                model score for every 10-second piece
  score_plot.png            score over the whole video, threshold line, Shorts shaded
  transcript.json, audio.wav  cached, so a second run is much faster
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import ytdlp_opts, BEST_MODEL, PIECE_SEC, TRIM_SHARE, MIN_CLIP_SEC, MAX_CLIP_SEC, MAX_CLIPS
from features import extract_raw, normalise, add_context, probe, visual_features
from metrics import smooth, find_moments, pick_moments, clip_range


def fail(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def download(url, outdir):
    import yt_dlp
    opts = {"format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/bv*+ba/b",
            "merge_output_format": "mp4", "outtmpl": str(outdir / "source.%(ext)s"),
            "writesubtitles": True, "subtitleslangs": ["live_chat"], "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(ytdlp_opts(**opts)) as ydl:
        ydl.download([url])
    chat = outdir / "source.live_chat.json"
    return outdir / "source.mp4", (chat if chat.exists() else None)


# ------------------------------------------------------------------ clip boundaries
def snap(t, candidates, window=8.0):
    """Move a cut to the nearest sentence boundary within +-window seconds (no cuts mid-word)."""
    c = [x for x in candidates if abs(x - t) <= window]
    return min(c, key=lambda x: abs(x - t)) if c else t


def clip_bounds(moment, transcript, duration):
    """Same clip range as in evaluation, then moved to sentence boundaries."""
    start, end = clip_range(moment)
    start = snap(start, [s["start"] for s in transcript["segments"]])
    end = snap(end, [s["end"] for s in transcript["segments"]])
    if end - start < MIN_CLIP_SEC:
        end = start + MIN_CLIP_SEC
    if end - start > MAX_CLIP_SEC:
        end = start + MAX_CLIP_SEC
    return max(0.0, start), min(duration, end)


def remove_overlaps(clips):
    """Two moments close together can give overlapping clips: cut both at the middle of the overlap."""
    clips = sorted(clips, key=lambda c: c["start"])
    for a, b in zip(clips, clips[1:]):
        if b["start"] < a["end"]:
            mid = (b["start"] + a["end"]) / 2
            a["end"], b["start"] = mid, mid
    return [c for c in clips if c["end"] - c["start"] >= MIN_CLIP_SEC / 2]


# ------------------------------------------------------------------ output files
def write_srt(transcript, start, end, path, words_per_line=5):
    def ts(x):
        x = max(0.0, x)
        return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(x % 1 * 1000):03d}"
    words = [w for s in transcript["segments"] for w in (s.get("words") or []) if start <= w["start"] < end]
    lines = []
    for i in range(0, len(words), words_per_line):
        chunk = words[i: i + words_per_line]
        text = "".join(w["word"] for w in chunk).strip()
        lines.append(f"{len(lines) + 1}\n{ts(chunk[0]['start'] - start)} --> {ts(min(chunk[-1]['end'], end) - start)}\n{text}\n")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return len(words)


def export_short(video, start, end, face_x, srt, out, w, h, subtitles=True):
    """Cut, crop to 9:16 around the face, scale to 1080x1920, burn subtitles."""
    cw = min(w, int(round(h * 9 / 16 / 2) * 2))
    x = int(np.clip(face_x * w - cw / 2, 0, w - cw))
    vf = f"crop={cw}:{h}:{x}:0,scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2"
    if subtitles and Path(srt).stat().st_size > 0:
        vf += (f",subtitles={Path(srt).name}:force_style='FontName=DejaVu Sans,FontSize=13,Bold=1,"
               f"Outline=2,Shadow=0,Alignment=2,MarginV=60'")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(Path(video).resolve()),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", Path(out).name]
    subprocess.run(cmd, check=True, cwd=Path(out).parent)          # run inside the output folder (srt path)


def plot_scores(scores, threshold, clips, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(scores)) * PIECE_SEC / 60
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for c in clips:
        ax.axvspan(c["start_sec"] / 60, c["end_sec"] / 60, color="#eb6834", alpha=0.2, lw=0)
        ax.text((c["start_sec"] + c["end_sec"]) / 120, 1.02, f"#{c['rank']}", ha="center", fontsize=8,
                transform=ax.get_xaxis_transform())
    ax.plot(t, scores, color="#2a78d6", lw=2, label="highlight score")
    if threshold is not None:
        ax.axhline(threshold, color="#2a78d6", ls=":", lw=1, label=f"threshold {threshold:.2f}")
    ax.set_xlabel("minutes"); ax.set_ylabel("score"); ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10, pad=14)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def mmss(sec):
    return f"{int(sec // 60)}m{int(sec % 60):02d}s"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Long video -> Shorts of all most-rewatched moments")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="video file (.mp4 .mkv .mov ...)")
    src.add_argument("--url", help="YouTube link")
    ap.add_argument("--chat", help="chat replay file (yt-dlp .live_chat.json, or .csv with time_sec,author,text)")
    ap.add_argument("--threshold", type=float, default=None, help="override the model's tuned threshold")
    ap.add_argument("--max-clips", type=int, default=MAX_CLIPS, help=f"at most this many Shorts (default {MAX_CLIPS})")
    ap.add_argument("--k", type=int, default=None, help="old mode: exactly the top-k moments, 2 min apart")
    ap.add_argument("--model", default=str(BEST_MODEL))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--language", default=None)
    ap.add_argument("--no-subtitles", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    # ---- 1. input checks
    if not Path(args.model).exists():
        fail(f"model file {args.model} not found - run train_compare.py first")
    pack = pickle.load(open(args.model, "rb"))
    if args.url:
        vid = args.url.split("v=")[-1].split("&")[0].split("/")[-1]
        outdir = Path(args.out) / vid
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"downloading {args.url} ...")
        video, chat = download(args.url, outdir)
    else:
        video = Path(args.input)
        if not video.exists():
            fail(f"file not found: {video}")
        outdir = Path(args.out) / video.stem
        outdir.mkdir(parents=True, exist_ok=True)
        chat = Path(args.chat) if args.chat else None
        if chat and not chat.exists():
            fail(f"chat file not found: {chat}")
    try:
        duration, w, h, has_audio = probe(video)
    except Exception:
        fail("this file is not a readable video (a photo, a document or a broken file?)")
    if not has_audio:
        fail("this file has no audio track")
    if w == 0:
        fail("this file has no picture (audio only) - Shorts need a video")
    if duration < 3 * 60:
        fail(f"video is only {duration:.0f} s long - use a video of at least 3 minutes")
    threshold = args.threshold if args.threshold is not None else pack.get("threshold")
    print(f"video: {video.name}, {duration / 60:.1f} min, {w}x{h}, chat: {'yes' if chat else 'no'}")
    print(f"model: {pack['name']} (feature set {pack['feature_set']}), threshold {threshold:.2f}")

    # ---- 2. features (same code as training)
    try:
        raw, transcript, face_track = extract_raw(video, outdir / "audio.wav", outdir / "transcript.json", chat,
                                                  with_visual=pack["feature_set"] == "B",
                                                  whisper_model=args.whisper_model, language=args.language)
    except Exception as e:
        fail(f"feature extraction failed: {e}\n(first run needs internet to download the Whisper model)")

    # ---- 3. score every piece
    scores = pack["model"].predict_proba(add_context(normalise(raw, pack["columns"]), pack["context"]))[:, 1]
    sm = smooth(scores)
    n = len(sm)
    keep = np.ones(n, bool)
    trim = max(1, int(n * TRIM_SHARE))
    keep[:trim] = keep[-trim:] = False
    pd.DataFrame({"piece": np.arange(n), "start_sec": np.arange(n) * PIECE_SEC, "score": scores.round(4),
                  "smoothed": sm.round(4), "above_threshold": (sm >= threshold) & keep}).to_csv(outdir / "scores.csv", index=False)

    # ---- 4. moments: all above the threshold (default) or exactly the top k
    if args.k:
        moments = [dict(first=p, last=p, peak=p, score=float(sm[p])) for p in pick_moments(sm, keep, args.k)]
    else:
        moments = find_moments(sm, threshold, keep)
        print(f"found {len(moments)} moments above the threshold")
        if not moments:
            print("no moment reached the threshold -> making the single best moment (try --threshold lower)")
            moments = [dict(first=p, last=p, peak=p, score=float(sm[p])) for p in pick_moments(sm, keep, 1)]
        if len(moments) > args.max_clips:
            print(f"keeping the best {args.max_clips} (change with --max-clips)")
            moments = moments[: args.max_clips]

    # ---- 5. one Short per moment
    clips = []
    for rank, m in enumerate(moments, 1):
        start, end = clip_bounds(m, transcript, duration)
        clips.append(dict(rank=rank, start=start, end=end, moment=m))
    clips = remove_overlaps(clips)
    out_clips = []
    for c in sorted(clips, key=lambda c: c["rank"]):
        start, end, m = round(c["start"], 2), round(c["end"], 2), c["moment"]
        track = [x for t, x in face_track if start <= t <= end]
        if not track:                                       # set A model: find the face only inside the clip
            _, tr = visual_features(video, n, start, end, faces_only=True)
            track = [x for _, x in tr]
        face_x = float(np.median(track)) if track else 0.5
        name = f"short_{c['rank']:02d}_{mmss(m['peak'] * PIECE_SEC)}"
        srt = outdir / f"{name}.srt"
        n_words = write_srt(transcript, start, end, srt)
        print(f"  #{c['rank']:<2d} {mmss(start)} -> {mmss(end)}  ({end - start:4.0f} s)  score {m['score']:.2f}  {name}.mp4")
        export_short(video, start, end, face_x, srt, outdir / f"{name}.mp4", w, h, subtitles=not args.no_subtitles)
        out_clips.append(dict(rank=c["rank"], file=f"{name}.mp4", start_sec=start, end_sec=end,
                              peak_sec=m["peak"] * PIECE_SEC, score=round(m["score"], 4), words=n_words,
                              text=" ".join(s["text"] for s in transcript["segments"] if start <= s["start"] < end)[:160]))
    json.dump(dict(video=str(video), model=pack["name"], feature_set=pack["feature_set"],
                   threshold=threshold, n_shorts=len(out_clips), clips=out_clips),
              open(outdir / "clips.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    plot_scores(sm, None if args.k else threshold, out_clips, outdir / "score_plot.png",
                f"{video.name}: {len(out_clips)} Shorts (shaded)")
    print(f"\n{len(out_clips)} Shorts in {time.time() - t0:.0f} s -> {outdir.resolve()}")


if __name__ == "__main__":
    main()
