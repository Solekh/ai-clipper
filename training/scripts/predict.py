"""Score a feature CSV (one row per 10-second piece, raw columns as produced by
AI-project/features.py) with a trained AI_FABLE model and list the moments.

  python scripts/predict.py --model results/benchmark/models/S5__temporal__XGBoost.pkl \
                            --features ../AI-project/data/features/VIDEO_ID.csv
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fable.features import stage_matrix          # noqa: E402
from fable.metrics import smooth, find_moments, clip_range  # noqa: E402
from fable.train import seq_input                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    d = pickle.load(open(args.model, "rb"))
    raw = pd.read_csv(args.features)
    v = dict(raw=raw, label=np.zeros(len(raw), int), has_chat=bool(raw.has_chat.max() > 0),
             has_face=bool((raw.face_visible > 0.3).mean() >= 0.2))
    if d["kind"] == "seq":
        s = d["model"].predict_video(seq_input(v, d["stage"]))
    else:
        s = d["model"].predict_proba(stage_matrix(v, d["stage"]))[:, 1]
    thr = args.threshold if args.threshold is not None else d["threshold"]
    sm = smooth(s)
    print(f"{d['name']} ({d['stage']}), threshold {thr:.3f}")
    for i, m in enumerate(find_moments(sm, thr), 1):
        a, b = clip_range(m)
        print(f"{i:2d}. {a / 60:6.2f}-{b / 60:6.2f} min  score {m['score']:.3f}")
    pd.DataFrame({"piece": np.arange(len(s)), "score": s, "smoothed": sm, "above": sm >= thr}).to_csv(
        Path(args.features).stem + "_scores.csv", index=False)


if __name__ == "__main__":
    main()
