"""
Step 3 - turn every downloaded video into a feature table (one row per 10-second piece).

For each data/raw/<id>.mp4 that has labels:
  data/audio/<id>.wav          16 kHz mono audio
  data/transcripts/<id>.json   Whisper words with timestamps (slowest step, cached)
  data/features/<id>.csv       RAW sound / text / chat / visual numbers

Safe to stop and restart: finished videos are skipped.

Usage:
  python build_dataset.py                          # all videos, Whisper "small"
  python build_dataset.py --whisper-model base     # faster, a bit less accurate
  python build_dataset.py --language ru            # skip language detection
  python build_dataset.py --only VIDEO_ID          # one video (for testing)
"""
import argparse
import time

from config import RAW_DIR, AUDIO_DIR, TRANSCRIPT_DIR, LABEL_DIR, FEATURE_DIR
from features import extract_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper-model", default="small", help="tiny / base / small / medium")
    ap.add_argument("--language", default=None, help="e.g. ru, en, uz (default: auto-detect)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--redo", action="store_true", help="recompute even if the feature file exists")
    args = ap.parse_args()

    videos = sorted(p for p in RAW_DIR.glob("*.mp4") if (LABEL_DIR / f"{p.stem}.csv").exists())
    if args.only:
        videos = [p for p in videos if p.stem == args.only]
    print(f"{len(videos)} videos with labels")
    for i, video in enumerate(videos, 1):
        vid = video.stem
        out = FEATURE_DIR / f"{vid}.csv"
        if out.exists() and not args.redo:
            continue
        t0 = time.time()
        print(f"[{i}/{len(videos)}] {vid}")
        chat = RAW_DIR / f"{vid}.live_chat.json"
        try:
            raw, _, _ = extract_raw(video, AUDIO_DIR / f"{vid}.wav", TRANSCRIPT_DIR / f"{vid}.json",
                                    chat if chat.exists() else None, with_visual=True,
                                    whisper_model=args.whisper_model, language=args.language)
        except Exception as e:
            print(f"   FAILED: {e}")
            continue
        raw.round(5).to_csv(out, index=False)
        print(f"   done in {time.time() - t0:.0f} s  (chat={int(raw.has_chat.max())}, "
              f"face seen in {(raw.face_visible > 0.3).mean():.0%} of pieces)")


if __name__ == "__main__":
    main()
