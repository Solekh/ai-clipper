"""Finding moments + evaluation metrics. clip.py uses the same functions, so the app does
exactly what was evaluated.

Words used here:
  piece   = 10 seconds of video
  moment  = a run of neighbouring highlight pieces (gaps of <= MERGE_GAP_PIECES are joined)
  clip    = the part of the video we cut for a moment (moment + 25 s before + 20 s after, max 60 s)
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from config import (PIECE_SEC, TOP_K, MIN_GAP_SEC, CLIP_BEFORE_SEC, CLIP_AFTER_SEC, MAX_CLIP_SEC,
                    MERGE_GAP_PIECES)


def smooth(scores, k=3):
    """Moving average over 3 pieces: one noisy piece should not win on its own."""
    if len(scores) < k:
        return np.asarray(scores, float)
    return np.convolve(np.pad(scores, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


# ------------------------------------------------------------------ moments
def group_runs(mask, merge_gap=MERGE_GAP_PIECES):
    """[F,T,T,F,F,T,F,...] -> list of (first_piece, last_piece) runs of True, joining small gaps."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap + 1:
            runs.append((int(start), int(prev)))
            start = i
        prev = i
    runs.append((int(start), int(prev)))
    return runs


def find_moments(scores, threshold, keep=None):
    """All moments where the (smoothed) score is above the threshold, best first.
    Returns dicts: first, last, peak (piece indexes) and score (peak score)."""
    s = np.asarray(scores, float)
    mask = s >= threshold
    if keep is not None:
        mask &= keep
    moments = []
    for a, b in group_runs(mask):
        peak = a + int(np.argmax(s[a: b + 1]))
        moments.append(dict(first=a, last=b, peak=peak, score=float(s[peak])))
    return sorted(moments, key=lambda m: -m["score"])


def real_moments(label):
    """The true moments of a video: runs of label-1 pieces."""
    return [dict(first=a, last=b) for a, b in group_runs(np.asarray(label) == 1)]


def clip_range(m):
    """Seconds (start, end) of the clip for a moment: 25 s before .. 20 s after, max 60 s around the peak."""
    start = m["first"] * PIECE_SEC - CLIP_BEFORE_SEC
    end = (m["last"] + 1) * PIECE_SEC + CLIP_AFTER_SEC
    if end - start > MAX_CLIP_SEC:
        centre = (m["peak"] + 0.5) * PIECE_SEC
        start, end = centre - MAX_CLIP_SEC / 2, centre + MAX_CLIP_SEC / 2
    return max(0.0, start), end


def moment_scores(pred, real):
    """Moment precision / recall / F1.
    precision = share of our clips that contain a real moment   (are our clips good?)
    recall    = share of real moments that one of our clips contains (did we find them all?)"""
    clips = [clip_range(m) for m in pred]
    spans = [(r["first"] * PIECE_SEC, (r["last"] + 1) * PIECE_SEC) for r in real]
    overlap = lambda c, r: c[0] < r[1] and r[0] < c[1]
    good_clips = sum(any(overlap(c, r) for r in spans) for c in clips)
    found = sum(any(overlap(c, r) for c in clips) for r in spans)
    p = good_clips / len(clips) if clips else 0.0
    r = found / len(spans) if spans else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


# ------------------------------------------------------------------ top-K (extra metric, and clip.py --k)
def pick_moments(scores, keep=None, k=TOP_K, gap_pieces=MIN_GAP_SEC // PIECE_SEC):
    """Indexes of the k best pieces that are at least `gap_pieces` apart."""
    s = np.asarray(scores, float).copy()
    if keep is not None:
        s[~keep] = -np.inf
    picks = []
    for p in np.argsort(-s, kind="stable"):
        if not np.isfinite(s[p]):
            break
        if all(abs(p - q) >= gap_pieces for q in picks):
            picks.append(int(p))
        if len(picks) == k:
            break
    return picks


def top3_recall(scores, heat, keep):
    """Of the 3 highest replay peaks, how many do our 3 best clips contain."""
    real = pick_moments(heat, keep)
    clips = [clip_range(dict(first=p, last=p, peak=p)) for p in pick_moments(smooth(scores), keep)]
    hits = sum(any(c[0] < (r + 2) * PIECE_SEC and (r - 1) * PIECE_SEC < c[1] for c in clips) for r in real)
    return hits / max(len(real), 1)


# ------------------------------------------------------------------ one video
def evaluate_video(scores, heat, label, threshold):
    keep = label >= 0
    s = smooth(scores)
    pred = find_moments(s, threshold, keep)
    real = real_moments(label)
    p, r, f1 = moment_scores(pred, real)
    # the same idea per 10-second piece (classic classification precision / recall)
    hit = (s >= threshold) & keep
    true = (label == 1)
    tp = int((hit & true).sum())
    piece_p = tp / hit.sum() if hit.sum() else 0.0
    piece_r = tp / true.sum() if true.sum() else 0.0
    top15 = heat >= np.quantile(heat[keep], 0.85)
    rho = spearmanr(scores[keep], heat[keep]).correlation
    return {
        "f1": f1, "precision": p, "recall": r,
        "piece_precision": piece_p, "piece_recall": piece_r,
        "n_pred": len(pred), "n_real": len(real),
        "top3_recall": top3_recall(scores, heat, keep),
        "rho": 0.0 if np.isnan(rho) else rho,
        "ap15": average_precision_score(top15[keep], scores[keep]),
    }


def tune_threshold(score_lists, labels):
    """Pick the threshold that gives the best average moment F1 on the given (validation) videos."""
    smoothed = [smooth(s) for s in score_lists]
    allv = np.concatenate([s[l >= 0] for s, l in zip(smoothed, labels)])
    candidates = np.unique(np.quantile(allv, np.linspace(0.5, 0.995, 40)))
    best_t, best_f1 = candidates[-1], -1.0
    reals = [real_moments(l) for l in labels]
    for t in candidates:
        f1 = np.mean([moment_scores(find_moments(s, t, l >= 0), r)[2] for s, l, r in zip(smoothed, labels, reals)])
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def bootstrap_diff(a, b, n=5000, seed=0):
    """95% interval for mean(a - b) over test videos (paired). If it is above 0, a is reliably better."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
