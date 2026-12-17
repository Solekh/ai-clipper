"""
Step 2 - make the labels (the "correct answers") from YouTube's Most-replayed heatmap.

For every data/meta/<id>.json with a heatmap -> data/labels/<id>.csv:
  piece, start_sec, end_sec, heat (0..1), label
  label  1 = highlight: one of the most rewatched pieces of THIS video (top 10%)
         0 = normal piece
        -1 = ignore: first / last 2% of the video (everyone sees the start) and sponsor / intro /
             outro segments from SponsorBlock (people skip to the end of an ad - not a highlight)

Usage:
  python labels.py                      # default rule: top 10%
  python labels.py --top 0.05           # experiment: top 5%
  python labels.py --min-heat 0.5       # experiment: top 10% AND replay value >= 0.5 (stricter)
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import META_DIR, LABEL_DIR, PIECE_SEC, TOP_SHARE, TRIM_SHARE


def make_labels(heatmap, duration, top_share=TOP_SHARE, min_heat=0.0, skip_segments=()):
    mids = np.array([(p["start_time"] + p["end_time"]) / 2 for p in heatmap])
    vals = np.array([p["value"] for p in heatmap])
    n = int(duration // PIECE_SEC)
    starts = np.arange(n) * PIECE_SEC
    heat = np.interp(starts + PIECE_SEC / 2, mids, vals)       # value at the middle of each piece

    keep = np.ones(n, bool)
    n_trim = max(1, int(n * TRIM_SHARE))
    keep[:n_trim] = keep[-n_trim:] = False                      # intro spike / end screen
    for s in skip_segments:                                     # sponsor / intro / outro segments
        overlap = np.clip(np.minimum(starts + PIECE_SEC, s["end"]) - np.maximum(starts, s["start"]), 0, None)
        keep &= overlap < PIECE_SEC / 2                         # ignore pieces that are mostly inside one

    # exactly the top `top_share` of the kept pieces, by rank (flat parts of the curve have equal
    # values; a plain ">= threshold" would then mark whole flat stretches as highlights)
    kept = np.flatnonzero(keep)
    n_top = max(1, int(round(top_share * len(kept))))
    top = kept[np.argsort(-heat[kept], kind="stable")[:n_top]]
    label = np.zeros(n, int)
    label[top] = 1
    label[heat < min_heat] = 0                                  # optional stricter rule
    label[~keep] = -1
    return pd.DataFrame({"piece": np.arange(n), "start_sec": starts, "end_sec": starts + PIECE_SEC,
                         "heat": heat.round(4), "label": label})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=float, default=TOP_SHARE)
    ap.add_argument("--min-heat", type=float, default=0.0)
    args = ap.parse_args()
    total = highlights = skipped = n_videos = 0
    for f in sorted(META_DIR.glob("*.json")):
        meta = json.load(open(f, encoding="utf-8"))
        if not meta.get("heatmap") or not meta.get("duration"):
            continue
        df = make_labels(meta["heatmap"], meta["duration"], args.top, args.min_heat, meta.get("skip_segments") or [])
        df.to_csv(LABEL_DIR / f"{meta['id']}.csv", index=False)
        n_videos += 1
        total += int((df.label >= 0).sum())
        highlights += int((df.label == 1).sum())
        skipped += int((df.label == -1).sum())
    print(f"labels for {n_videos} videos: {total:,} pieces used, {highlights:,} highlights "
          f"({highlights / max(total, 1):.1%}), {skipped:,} pieces ignored (start/end/sponsor)")


if __name__ == "__main__":
    main()
