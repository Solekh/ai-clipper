"""Data loading: feature CSVs + label CSVs -> one validated table, plus per-video objects.

A "video" dict is the unit everything else works with:
    id, channel, split, batch, raw (DataFrame of raw feature columns, one row per piece),
    heat (replay value per piece), label (1 / 0 / -1), has_chat, has_face
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

META_COLS = ["video_id", "piece", "start_sec", "end_sec", "heat", "label"]


def _video_meta(vid):
    p = C.META_DIR / f"{vid}.json"
    if not p.exists():
        return {"channel": vid, "title": "", "duration": np.nan, "views": np.nan, "was_live": False}
    m = json.load(open(p, encoding="utf-8"))
    return {"channel": m.get("channel_id") or m.get("uploader_id") or vid, "title": m.get("title", ""),
            "duration": m.get("duration", np.nan), "views": m.get("view_count", np.nan),
            "was_live": bool(m.get("was_live", False))}


def build_dataset(feature_dir=C.FEATURE_DIR, label_dir=C.LABEL_DIR, verbose=True):
    """Join every feature CSV with its label CSV by piece index and validate the result.

    Returns (pieces DataFrame, videos DataFrame). Ignored pieces (label -1) are KEPT in the
    piece table (they are needed to keep piece indices contiguous for the context window and
    moment detection) and excluded later via label >= 0.
    """
    feats = {p.stem: p for p in Path(feature_dir).glob("*.csv")}
    labs = {p.stem: p for p in Path(label_dir).glob("*.csv")}
    ids = sorted(feats.keys() & labs.keys())
    if not ids:
        raise RuntimeError(f"No videos with both features ({feature_dir}) and labels ({label_dir})")
    tables, vrows, problems = [], [], []
    for vid in ids:
        f = pd.read_csv(feats[vid])
        l = pd.read_csv(labs[vid])
        missing = set(C.ALL_RAW) - set(f.columns)
        if missing:
            problems.append(f"{vid}: feature file missing columns {sorted(missing)}")
            continue
        n = min(len(f), len(l))
        if abs(len(f) - len(l)) > 1:
            problems.append(f"{vid}: {len(f)} feature rows vs {len(l)} label rows (kept first {n})")
        f, l = f.iloc[:n].reset_index(drop=True), l.iloc[:n].reset_index(drop=True)
        if "piece" in f and not (f.piece.to_numpy() == l.piece.to_numpy()).all():
            problems.append(f"{vid}: piece indices differ between features and labels")
            continue
        if not np.isfinite(f[C.ALL_RAW].to_numpy(float)).all():
            problems.append(f"{vid}: non-finite feature values")
            continue
        if not set(l.label.unique()) <= {-1, 0, 1}:
            problems.append(f"{vid}: labels outside {{-1,0,1}}")
            continue
        t = pd.DataFrame({"video_id": vid, "piece": l.piece.astype(int), "start_sec": l.start_sec,
                          "end_sec": l.end_sec, "heat": l.heat.astype(float), "label": l.label.astype(int)})
        t = pd.concat([t, f[C.ALL_RAW].astype(float)], axis=1)
        tables.append(t)
        used = t.label >= 0
        meta = _video_meta(vid)
        vrows.append(dict(video_id=vid, channel=meta["channel"], title=meta["title"], duration_sec=meta["duration"],
                          views=meta["views"], was_live=meta["was_live"], n_pieces=int(used.sum()),
                          n_pos=int((t.label == 1).sum()), n_ignored=int((~used).sum()),
                          has_chat=int(f.has_chat.max() > 0), has_face=int((f.face_visible > 0.3).mean() >= 0.2)))
    if verbose:
        for p in problems:
            print("  [data] " + p)
    pieces = pd.concat(tables, ignore_index=True)
    videos = pd.DataFrame(vrows)
    return pieces, videos


def freeze_dataset(verbose=True):
    """Write data/dataset.csv and data/videos.csv (the labelled dataset snapshot)."""
    pieces, videos = build_dataset(verbose=verbose)
    pieces.to_csv(C.DATASET_FILE, index=False)
    videos.to_csv(C.VIDEO_TABLE, index=False)
    if verbose:
        used = pieces[pieces.label >= 0]
        print(f"dataset: {videos.shape[0]} videos, {len(used):,} usable pieces, "
              f"{int((used.label == 1).sum()):,} highlights ({(used.label == 1).mean():.1%}), "
              f"{int((pieces.label < 0).sum()):,} ignored -> {C.DATASET_FILE}")
    return pieces, videos


def load_videos(split_file=C.SPLIT_FILE, dataset_file=C.DATASET_FILE, video_table=C.VIDEO_TABLE,
                batches=None, video_ids=None):
    """Load per-video dicts with their split. Optionally restrict to batches (1-based, cumulative
    list) or an explicit list of video ids."""
    if not Path(dataset_file).exists():
        freeze_dataset()
    pieces = pd.read_csv(dataset_file)
    vt = pd.read_csv(video_table)
    split = pd.read_csv(split_file)
    vt = vt.merge(split[["video_id", "split", "batch"]], on="video_id", how="inner")
    if batches is not None:
        vt = vt[vt.batch.isin(batches)]
    if video_ids is not None:
        vt = vt[vt.video_id.isin(video_ids)]
    videos = []
    for _, r in vt.iterrows():
        t = pieces[pieces.video_id == r.video_id].sort_values("piece")
        videos.append(dict(id=r.video_id, channel=r.channel, split=r.split, batch=int(r.batch),
                           raw=t[C.ALL_RAW].reset_index(drop=True), heat=t.heat.to_numpy(float),
                           label=t.label.to_numpy(int), has_chat=bool(r.has_chat), has_face=bool(r.has_face)))
    return videos


def by_split(videos):
    return ([v for v in videos if v["split"] == "train"], [v for v in videos if v["split"] == "val"],
            [v for v in videos if v["split"] == "test"])
