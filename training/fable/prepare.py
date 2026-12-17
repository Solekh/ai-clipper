"""Step 1+2 - freeze the labelled dataset and the 80/10/10 video split.

  python -m fable.prepare            # builds data/dataset.csv, data/videos.csv, data/split.csv
  python -m fable.prepare --check    # only validate what is there (labels, split, leakage)

Re-running after new videos were added keeps every existing split assignment (append-only) and
places the new videos in the next 100-video batch.
"""
import argparse

import pandas as pd

from . import config as C
from .data import freeze_dataset
from .splits import make_split, check_split


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reset-split", action="store_true", help="forget the old split (test videos may change!)")
    args = ap.parse_args(argv)

    pieces, videos = freeze_dataset()
    used = pieces[pieces.label >= 0]
    share = used.groupby("video_id").label.mean()
    print(f"highlight share per video: min {share.min():.3f}, max {share.max():.3f} (target {C.TOP_SHARE})")
    bad = share[(share - C.TOP_SHARE).abs() > 0.02]
    if len(bad):
        print(f"  WARNING: {len(bad)} videos deviate from the {C.TOP_SHARE:.0%} rule: {list(bad.index)}")
    print(f"videos with chat: {videos.has_chat.sum()}, with faces: {videos.has_face.sum()}, "
          f"channels: {videos.channel.nunique()}, duration {videos.duration_sec.min() / 60:.0f}-"
          f"{videos.duration_sec.max() / 60:.0f} min")

    existing = pd.read_csv(C.SPLIT_FILE) if C.SPLIT_FILE.exists() and not args.reset_split else None
    if args.check and existing is None:
        raise SystemExit("no split file yet - run without --check")
    split = existing if args.check else make_split(videos[["video_id", "channel", "has_chat"]], existing, seed=args.seed)
    table = check_split(split)
    if not args.check:
        split.to_csv(C.SPLIT_FILE, index=False)
    counts = split.split.value_counts()
    print(f"split (video-level, channel-grouped, append-only): "
          + ", ".join(f"{s} {counts.get(s, 0)} ({counts.get(s, 0) / len(split):.0%})" for s in ("train", "val", "test"))
          + f"; batches: {sorted(split.batch.unique())}")
    print(table.rename(columns={0: "no chat", 1: "with chat"}))
    print(f"-> {C.SPLIT_FILE}")


if __name__ == "__main__":
    main()
