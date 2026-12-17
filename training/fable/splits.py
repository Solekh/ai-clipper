"""Video-level splits.

1. make_split(): 80 / 10 / 10 by VIDEO, channel-grouped (a channel never spans two splits),
   balanced for chat / no-chat videos. APPEND-ONLY: when new videos arrive (the next batch of
   100) existing assignments are kept, so test videos can never leak into training later.
2. grouped_folds(): channel-grouped K folds over ALL videos for cross-validated metrics - with
   50 videos a single 5-video test set is far too noisy to rank models, CV uses every video
   as a test video exactly once.
"""
import numpy as np
import pandas as pd

from . import config as C


def _assign(df, rng, ratios, existing_counts):
    """Greedy channel assignment: shuffle channels, give each to the split that is furthest
    below its target share (by video count), separately for chat / no-chat videos."""
    df = df.copy()
    df["split"] = None
    total = len(df) + sum(existing_counts.values())
    counts = dict(existing_counts)
    for chat_value in (1, 0):
        part = df[df.has_chat == chat_value]
        channels = list(part.channel.unique())
        rng.shuffle(channels)
        # big channels first so small ones can fill the gaps
        channels.sort(key=lambda ch: -(part.channel == ch).sum())
        for ch in channels:
            size = int((df.channel == ch).sum())
            deficit = {s: ratios[s] * total - counts[s] for s in ratios}
            target = max(deficit, key=deficit.get)
            df.loc[df.channel == ch, "split"] = target
            counts[target] += size
    return df


def make_split(videos, existing=None, seed=42, ratios=C.SPLIT_RATIOS, batch_size=C.BATCH_SIZE_VIDEOS):
    """videos: DataFrame with video_id, channel, has_chat. existing: previous split.csv (or None).
    Returns the full split table: video_id, split, channel, has_chat, batch."""
    rng = np.random.default_rng(seed)
    if existing is None or len(existing) == 0:
        existing = pd.DataFrame(columns=["video_id", "split", "channel", "has_chat", "batch"])
    existing = existing.copy()
    new = videos[~videos.video_id.isin(existing.video_id)].copy()
    if new.empty:
        return existing
    # channels already placed must stay in their split
    chan_split = dict(zip(existing.channel, existing.split))
    locked = new[new.channel.isin(chan_split)].copy()
    locked["split"] = locked.channel.map(chan_split)
    free = new[~new.channel.isin(chan_split)]
    counts = {s: int((existing.split == s).sum() + (locked.split == s).sum()) for s in ratios}
    placed = _assign(free, rng, ratios, counts) if len(free) else free.assign(split=[])
    out = pd.concat([locked, placed], ignore_index=True)
    start = len(existing)
    out["batch"] = [(start + i) // batch_size + 1 for i in range(len(out))]
    cols = ["video_id", "split", "channel", "has_chat", "batch"]
    return pd.concat([existing[cols], out[cols]], ignore_index=True)


def check_split(split):
    """Raise if a channel appears in more than one split."""
    leak = split.groupby("channel").split.nunique()
    leak = leak[leak > 1]
    if len(leak):
        raise ValueError(f"channel leakage across splits: {list(leak.index)}")
    return split.groupby(["split", "has_chat"]).size().unstack(fill_value=0)


def grouped_folds(videos, n_folds=C.CV_FOLDS, seed=0):
    """Yield (train_videos, val_videos, test_videos) n_folds times. Channels stay together.
    val = INNER_VAL_SHARE of the training videos (for early stopping / threshold tuning)."""
    rng = np.random.default_rng(seed)
    channels = sorted({v["channel"] for v in videos})
    rng.shuffle(channels)
    sizes = {ch: sum(v["channel"] == ch for v in videos) for ch in channels}
    fold_of, load = {}, [0] * n_folds
    for ch in sorted(channels, key=lambda c: -sizes[c]):      # largest channel first, to the emptiest fold
        k = int(np.argmin(load))
        fold_of[ch] = k
        load[k] += sizes[ch]
    for k in range(n_folds):
        test = [v for v in videos if fold_of[v["channel"]] == k]
        rest = [v for v in videos if fold_of[v["channel"]] != k]
        rest_ch = sorted({v["channel"] for v in rest})
        rng2 = np.random.default_rng(seed * 100 + k)
        rng2.shuffle(rest_ch)
        n_val, val_ch, got = max(2, round(C.INNER_VAL_SHARE * len(rest))), set(), 0
        for ch in rest_ch:
            if got >= n_val:
                break
            val_ch.add(ch)
            got += sizes[ch]
        val = [v for v in rest if v["channel"] in val_ch]
        train = [v for v in rest if v["channel"] not in val_ch]
        yield train, val, test
