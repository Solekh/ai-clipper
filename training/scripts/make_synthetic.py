"""Synthetic feature / label CSVs in the AI-project layout, used by the tests and `--demo` runs.
The data are fake; they only prove that the pipeline runs end to end."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = ["loud", "loud_jump", "pitch", "silence", "sharp", "words_ps", "laughs", "excl", "chat", "chat_laughs",
       "has_chat", "smile", "mouth_open", "surprise", "face_visible", "head_move", "motion", "scene_cuts"]


def make(root, n_videos=24, seed=0):
    root = Path(root)
    for d in ("features", "labels", "meta"):
        (root / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n_videos):
        vid = f"vid{i:03d}"
        n = int(rng.integers(120, 300))
        chat = i % 3 == 0
        face = i % 4 != 0
        signal = np.convolve(rng.normal(size=n), np.ones(4) / 4, mode="same")
        f = pd.DataFrame({c: rng.normal(size=n) for c in RAW})
        f["loud"] = -30 + 4 * signal + rng.normal(scale=2, size=n)
        f["words_ps"] = 2.8 + 0.5 * signal + rng.normal(scale=0.5, size=n)
        f["laughs"] = rng.poisson(np.exp(signal) * 0.3)
        f["excl"] = rng.poisson(0.2, n)
        f["scene_cuts"] = rng.poisson(0.5, n)
        f["chat"] = (np.exp(signal) * 0.5) if chat else 0.0
        f["chat_laughs"] = rng.poisson(0.2, n) if chat else 0
        f["has_chat"] = float(chat)
        f["face_visible"] = (rng.random(n) < 0.8).astype(float) if face else 0.0
        for c in ("smile", "mouth_open", "surprise", "head_move"):
            f[c] = np.clip(0.3 + 0.2 * signal + rng.normal(scale=0.2, size=n), 0, 1) * f["face_visible"]
        f["motion"] = np.abs(rng.normal(scale=0.03, size=n))
        f.insert(0, "piece", np.arange(n))
        f.to_csv(root / "features" / f"{vid}.csv", index=False)
        heat = (signal - signal.min()) / (np.ptp(signal) + 1e-9)
        label = np.zeros(n, int)
        trim = int(0.02 * n)
        valid = np.ones(n, bool); valid[:trim] = False; valid[n - trim:] = False
        k = int(round(0.1 * valid.sum()))
        order = np.argsort(-np.where(valid, heat, -1))
        label[order[:k]] = 1
        label[~valid] = -1
        pd.DataFrame({"piece": np.arange(n), "start_sec": np.arange(n) * 10, "end_sec": np.arange(n) * 10 + 10,
                      "heat": heat, "label": label}).to_csv(root / "labels" / f"{vid}.csv", index=False)
        json.dump({"id": vid, "channel_id": f"chan{i % 9}", "title": f"demo {i}", "duration": n * 10,
                   "view_count": 123456, "was_live": chat}, open(root / "meta" / f"{vid}.json", "w"))
    return root


if __name__ == "__main__":
    import sys
    print(make(sys.argv[1] if len(sys.argv) > 1 else "demo_data"))
