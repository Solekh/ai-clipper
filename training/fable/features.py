"""Feature engineering - incremental stages.

normalise()  : raw per-video values -> z-scores "how unusual for THIS video" (same rule as the
               AI-project app, so a trained model can be used by clip.py).
add_context(): neighbour window (+-CONTEXT pieces).
temporal()   : extra engineered columns: rolling mean/std (1 min), deltas, relative position in video.
stage_matrix(): builds the model input for one video for a named FEATURE_STAGE.

Add a new stage by extending config.FEATURE_STAGES (or a new transform here); train.py and the
report pick it up automatically and show whether the addition improved anything.
"""
import numpy as np
import pandas as pd

from . import config as C


def normalise(raw, columns, hide=()):
    df = raw.copy()
    for g in hide:
        for c in C.GROUPS[g]:
            df[c] = 0.0
    out = np.zeros((len(df), len(columns)), np.float32)
    face_ok = df["face_visible"].to_numpy() > 0.3 if "face_visible" in df else np.zeros(len(df), bool)
    for j, c in enumerate(columns):
        x = df[c].to_numpy(float)
        if c in C.FLAGS:
            out[:, j] = x
            continue
        if c in C.COUNTS:
            x = np.log1p(np.clip(x, 0, None))
        valid = face_ok if c in C.FACE_EXPRESSION else np.ones(len(x), bool)
        if c in C.CHAT and df["has_chat"].max() == 0:
            valid = np.zeros(len(x), bool)
        if valid.sum() >= 5 and x[valid].std() > 1e-8:
            z = (x - x[valid].mean()) / x[valid].std()
            z[~valid] = 0.0                       # missing signal = "normal", never "boring"
        else:
            z = np.zeros(len(x))
        out[:, j] = np.clip(z, -5, 5)
    return out


def add_context(X, context=C.CONTEXT):
    if context == 0:
        return X
    p = np.pad(X, ((context, context), (0, 0)), mode="edge")
    return np.hstack([p[k: k + len(X)] for k in range(2 * context + 1)])


def temporal(Z, win=6):
    """Engineered temporal columns from the normalised per-piece matrix Z (pieces x f):
    rolling mean and std over `win` pieces (1 minute), first difference, and the relative
    position of the piece in the video (replay curves have a known shape over time)."""
    df = pd.DataFrame(Z)
    roll = df.rolling(win, center=True, min_periods=1)
    pos = np.linspace(0, 1, len(Z))[:, None].astype(np.float32)
    return np.hstack([roll.mean().to_numpy(np.float32), roll.std().fillna(0).to_numpy(np.float32),
                      df.diff().fillna(0).to_numpy(np.float32), pos, (pos - 0.5) ** 2])


def stage_columns(stage):
    groups, _, _ = C.FEATURE_STAGES[stage]
    return [c for g in groups for c in C.GROUPS[g]]


def stage_matrix(video, stage, hide=()):
    """Model input for one video (pieces x n_inputs) for a named feature stage."""
    groups, context, use_temporal = C.FEATURE_STAGES[stage]
    cols = stage_columns(stage)
    Z = normalise(video["raw"], cols, hide)
    X = add_context(Z, context)
    if use_temporal:
        X = np.hstack([X, temporal(Z)])
    return X.astype(np.float32)


def stage_n_inputs(stage):
    groups, context, use_temporal = C.FEATURE_STAGES[stage]
    f = len(stage_columns(stage))
    n = f * (2 * context + 1)
    if use_temporal:
        n += 3 * f + 2
    return n


def feature_names(stage):
    groups, context, use_temporal = C.FEATURE_STAGES[stage]
    cols = stage_columns(stage)
    names = [f"{c}@{k:+d}" if k else c for k in range(-context, context + 1) for c in cols] if context else list(cols)
    if use_temporal:
        names += [f"{c}_rmean" for c in cols] + [f"{c}_rstd" for c in cols] + [f"{c}_diff" for c in cols]
        names += ["position", "position_sq"]
    return names


def training_rows(videos, stage, copies=True):
    """Stack training rows of all videos. copies=True adds a 'signal hidden' copy of every video
    that has chat / faces, so models learn that a missing signal is not a boring moment."""
    groups = C.FEATURE_STAGES[stage][0]
    Xs, ys, gs = [], [], []
    for v in videos:
        variants = [()]
        if copies:
            if v["has_chat"] and "chat" in groups:
                variants.append(("chat",))
            if v["has_face"] and "visual" in groups:
                variants.append(("visual",))
                if v["has_chat"] and "chat" in groups:
                    variants.append(("chat", "visual"))
        keep = v["label"] >= 0
        for hide in variants:
            Xs.append(stage_matrix(v, stage, hide)[keep])
            ys.append(v["label"][keep])
            gs.append(np.full(keep.sum(), v["id"], dtype=object))
    return np.vstack(Xs), np.concatenate(ys).astype(np.float32), np.concatenate(gs)
