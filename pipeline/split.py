"""
Step 4 - split videos into train / validation / test (70 / 15 / 15).

Rules that keep the test honest:
  * split by WHOLE VIDEO, never by piece
  * all videos of one channel go to the same split (the model can't memorise a streamer)
  * chat and no-chat videos are spread over all splits

Writes data/split.csv (video_id, split, channel, has_chat). Run once and keep the file:
re-running with the same --seed gives the same split.

Usage:
  python split.py
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import META_DIR, FEATURE_DIR, LABEL_DIR, SPLIT_FILE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()

    rows = []
    for f in sorted(FEATURE_DIR.glob("*.csv")):
        vid = f.stem
        if not (LABEL_DIR / f"{vid}.csv").exists():
            continue
        meta_path = META_DIR / f"{vid}.json"
        meta = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else {}
        channel = meta.get("channel_id") or meta.get("uploader_id") or vid
        has_chat = int(pd.read_csv(f, usecols=["has_chat"]).has_chat.max())
        rows.append((vid, channel, has_chat))
    df = pd.DataFrame(rows, columns=["video_id", "channel", "has_chat"])
    if df.empty:
        raise SystemExit("No videos with both features and labels. Run build_dataset.py and labels.py first.")

    rng = np.random.default_rng(args.seed)
    df["split"] = "train"
    # do chat-channels and no-chat-channels separately so both kinds appear in every split
    for chat_value in (1, 0):
        part = df[df.has_chat == chat_value]
        channels = np.array(part.channel.unique(), dtype=object)
        rng.shuffle(channels)
        n = len(part)
        counts = {"test": 0, "val": 0}
        for ch in channels:
            size = (part.channel == ch).sum()
            if counts["test"] < args.test * n:
                target = "test"
            elif counts["val"] < args.val * n:
                target = "val"
            else:
                target = "train"
            df.loc[df.channel == ch, "split"] = target
            if target in counts:
                counts[target] += size

    df[["video_id", "split", "channel", "has_chat"]].to_csv(SPLIT_FILE, index=False)
    print(df.groupby(["split", "has_chat"]).size().unstack(fill_value=0)
            .rename(columns={0: "no chat", 1: "with chat"}))


if __name__ == "__main__":
    main()
