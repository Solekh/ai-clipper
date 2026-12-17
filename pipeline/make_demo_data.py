"""
Makes MADE-UP data (feature + label files) so you can test train_compare.py before your real
dataset is ready. The numbers mean nothing - never put demo results in your report.

Built-in situations, like real videos:
  * loud laugh     : sound + laugh words + chat + smile
  * silent funny face : smile / mouth open + chat, sound stays normal
  * verbal punchline : words + chat, little sound change
  * distractors    : loud music (no words, no faces) and loud arguments (no laughs, no smiles)
  * some highlights are not explained by any feature (like real life)
  * ~50% of videos have chat, ~70% show a face

Usage:
  CLIPPER_DATA=demo_data python make_demo_data.py --videos 120
  CLIPPER_DATA=demo_data python split.py
  CLIPPER_DATA=demo_data CLIPPER_RESULTS=demo_results python train_compare.py --quick
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import FEATURE_DIR, LABEL_DIR, META_DIR, PIECE_SEC, SOUND, TEXT, CHAT, VISUAL
from labels import make_labels


def bump(t, c, w):
    return np.exp(-((t - c) / w) ** 2)


def make_video(rng, minutes):
    T = int(minutes * 60 // PIECE_SEC)
    t = np.arange(T)
    has_chat = rng.random() < 0.5
    has_face = rng.random() < 0.7
    n_hl = max(3, int(minutes / 8))
    peaks = rng.choice(np.arange(8, T - 8), n_hl, replace=False)
    kinds = rng.choice(["loud_laugh", "silent_face", "punchline", "unexplained"], n_hl, p=[0.45, 0.2, 0.2, 0.15])
    if not has_face:
        kinds = np.where(kinds == "silent_face", "unexplained", kinds)
    heat = 0.22 + 0.06 * rng.standard_normal(T).cumsum() / np.sqrt(T) + 0.03 * rng.standard_normal(T)
    snd, txt, cht, face = (np.zeros(T) for _ in range(4))
    for c, kind in zip(peaks, kinds):
        strength = rng.uniform(0.5, 1.0)
        heat += strength * bump(t, c, rng.uniform(1.5, 3))
        s = rng.uniform(0.5, 1.3)                         # how clearly the signals show it
        if kind == "loud_laugh":
            snd += s * bump(t, c, 1.5); txt += s * bump(t, c, 1.2); cht += s * bump(t, c + 1, 1.5); face += s * bump(t, c, 1.5)
        elif kind == "silent_face":
            face += 1.3 * s * bump(t, c, 1.5); cht += 0.8 * s * bump(t, c + 1, 1.5)
        elif kind == "punchline":
            txt += 1.2 * s * bump(t, c, 1.2); cht += s * bump(t, c + 1, 1.5); snd += 0.3 * s * bump(t, c, 1.5)
    music = sum(bump(t, c, 2) for c in rng.choice(T, rng.integers(1, 4)))
    argue = sum(bump(t, c, 2) for c in rng.choice(T, rng.integers(0, 3)))
    noise = lambda scale=1.0: scale * rng.standard_normal(T)
    base_db, base_pitch = rng.uniform(-38, -26), rng.uniform(25, 55)     # every video sounds different
    raw = {
        "loud": base_db + 7 * snd + 8 * music + 6 * argue + noise(1.5),
        "pitch": np.clip(base_pitch + 25 * snd + 10 * argue + noise(6), 0, None),
        "silence": np.clip(0.15 - 0.1 * snd - 0.1 * argue + 0.05 * music + noise(0.05), 0, 1),
        "sharp": 1900 + 600 * snd + 300 * music + noise(150),
        "words_ps": np.clip(2.2 + 0.6 * txt - 1.5 * music + 0.8 * argue + noise(0.4), 0, None),
        "laughs": rng.poisson(np.clip(0.05 + 2.5 * txt + 1.5 * snd, 0, None)),
        "excl": rng.poisson(np.clip(0.3 + 2 * txt + 2 * argue, 0, None)),
    }
    raw["loud_jump"] = np.diff(raw["loud"], prepend=raw["loud"][0])
    if has_chat:
        raw["chat"] = np.clip(1 + 2.5 * cht + 0.5 * argue + noise(0.3), 0, None)
        raw["chat_laughs"] = rng.poisson(np.clip(0.5 + 12 * cht, 0, None))
    else:
        raw["chat"], raw["chat_laughs"] = np.zeros(T), np.zeros(T)
    raw["has_chat"] = np.full(T, float(has_chat))
    if has_face:
        vis = np.clip(rng.normal(0.9, 0.1, T), 0, 1)
        raw.update(smile=np.clip(0.15 + 0.6 * face + noise(0.08), 0, 1), mouth_open=np.clip(0.1 + 0.5 * face + 0.2 * argue + noise(0.08), 0, 1),
                   surprise=np.clip(0.1 + 0.3 * face + noise(0.06), 0, 1), face_visible=vis,
                   head_move=np.clip(0.05 + 0.15 * face + 0.05 * argue + noise(0.03), 0, None))
    else:
        raw.update({c: np.zeros(T) for c in ("smile", "mouth_open", "surprise", "face_visible", "head_move")})
    raw["motion"] = np.clip(0.03 + 0.03 * face + 0.02 * music + noise(0.01), 0, None)
    raw["scene_cuts"] = rng.poisson(0.2 + 0.5 * music, T).astype(float)
    df = pd.DataFrame({c: raw[c] for c in SOUND + TEXT + CHAT + VISUAL})
    df.insert(0, "piece", t)
    heat = np.clip(heat, 0, None)
    heat = heat / heat.max()
    heatmap = [{"start_time": float(s), "end_time": float(s + T * PIECE_SEC / 100), "value": float(v)}
               for s, v in zip(np.linspace(0, T * PIECE_SEC, 100, endpoint=False),
                               np.interp(np.linspace(0, T - 1, 100), t, heat))]
    return df, heatmap, T * PIECE_SEC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    for i in range(args.videos):
        vid = f"demo{i:03d}"
        df, heatmap, duration = make_video(rng, rng.uniform(20, 60))
        df.round(5).to_csv(FEATURE_DIR / f"{vid}.csv", index=False)
        make_labels(heatmap, duration).to_csv(LABEL_DIR / f"{vid}.csv", index=False)
        json.dump({"id": vid, "channel_id": f"ch{i // 2}", "duration": duration, "heatmap": heatmap},
                  open(META_DIR / f"{vid}.json", "w"))
    print(f"{args.videos} demo videos written to {FEATURE_DIR.parent}")


if __name__ == "__main__":
    main()
