"""Evaluation.

Per video we compute three families of metrics, then average over videos (every video counts
the same, long videos do not dominate) and attach 95 % bootstrap confidence intervals.

  piece metrics   : ROC-AUC, PR-AUC (average precision), F1 / precision / recall / balanced
                    accuracy / MCC at the tuned threshold, Brier score
  ranking metrics : Spearman rho vs the replay curve, AP@15 (top-15 % replay pieces), P@10 %
  moment metrics  : moment precision / recall / F1 - what the app actually does: do our clips
                    contain real most-replayed moments, and did we find them all

Chance levels (what a random model gets) are reported alongside, so nobody mistakes a 0.10
PR-AUC for a result.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

from . import config as C


def smooth(scores, k=C.SMOOTH_K):
    if len(scores) < k:
        return np.asarray(scores, float)
    return np.convolve(np.pad(scores, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def group_runs(mask, merge_gap=C.MERGE_GAP_PIECES):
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
    s = np.asarray(scores, float)
    mask = s >= threshold
    if keep is not None:
        mask &= keep
    out = []
    for a, b in group_runs(mask):
        peak = a + int(np.argmax(s[a: b + 1]))
        out.append(dict(first=a, last=b, peak=peak, score=float(s[peak])))
    return sorted(out, key=lambda m: -m["score"])


def real_moments(label):
    return [dict(first=a, last=b) for a, b in group_runs(np.asarray(label) == 1)]


def clip_range(m):
    start = m["first"] * C.PIECE_SEC - C.CLIP_BEFORE_SEC
    end = (m["last"] + 1) * C.PIECE_SEC + C.CLIP_AFTER_SEC
    if end - start > C.MAX_CLIP_SEC:
        centre = (m["peak"] + 0.5) * C.PIECE_SEC
        start, end = centre - C.MAX_CLIP_SEC / 2, centre + C.MAX_CLIP_SEC / 2
    return max(0.0, start), end


def moment_scores(pred, real):
    clips = [clip_range(m) for m in pred]
    spans = [(r["first"] * C.PIECE_SEC, (r["last"] + 1) * C.PIECE_SEC) for r in real]
    overlap = lambda c, r: c[0] < r[1] and r[0] < c[1]
    good = sum(any(overlap(c, r) for r in spans) for c in clips)
    found = sum(any(overlap(c, r) for c in clips) for r in spans)
    p = good / len(clips) if clips else 0.0
    r = found / len(spans) if spans else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate_video(scores, heat, label, threshold):
    keep = label >= 0
    scores = np.asarray(scores, float)
    s = smooth(scores)
    y = (label[keep] == 1).astype(int)
    p_raw = np.clip(scores[keep], 0, 1)
    pred_bin = (s[keep] >= threshold).astype(int)
    pm, rm, f1m = moment_scores(find_moments(s, threshold, keep), real_moments(label))
    top15 = heat[keep] >= np.quantile(heat[keep], 0.85)
    k = max(1, int(round(0.10 * keep.sum())))
    top_idx = np.argsort(-scores[keep], kind="stable")[:k]
    rho = spearmanr(scores[keep], heat[keep]).correlation
    one_class = y.min() == y.max()
    return {
        "moment_f1": f1m, "moment_precision": pm, "moment_recall": rm,
        "n_pred": len(find_moments(s, threshold, keep)), "n_real": len(real_moments(label)),
        "roc_auc": np.nan if one_class else roc_auc_score(y, scores[keep]),
        "pr_auc": np.nan if one_class else average_precision_score(y, scores[keep]),
        "f1": f1_score(y, pred_bin, zero_division=0),
        "precision": precision_score(y, pred_bin, zero_division=0),
        "recall": recall_score(y, pred_bin, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred_bin) if not one_class else np.nan,
        "mcc": matthews_corrcoef(y, pred_bin) if not one_class else np.nan,
        "brier": brier_score_loss(y, p_raw),
        "spearman": 0.0 if np.isnan(rho) else float(rho),
        "ap15": np.nan if top15.min() == top15.max() else average_precision_score(top15, scores[keep]),
        "p_at_10pct": float(y[top_idx].mean()),
        "pos_rate": float(y.mean()),
    }


def tune_threshold(score_lists, labels, objective="moment_f1"):
    """Threshold maximising the mean per-video objective on the validation videos."""
    sm = [smooth(s) for s in score_lists]
    allv = np.concatenate([s[l >= 0] for s, l in zip(sm, labels)])
    cands = np.unique(np.quantile(allv, np.linspace(0.5, 0.995, 60)))
    reals = [real_moments(l) for l in labels]
    best_t, best = float(cands[-1]), -1.0
    for t in cands:
        if objective == "moment_f1":
            v = np.mean([moment_scores(find_moments(s, t, l >= 0), r)[2] for s, l, r in zip(sm, labels, reals)])
        else:
            v = np.mean([f1_score((l[l >= 0] == 1).astype(int), (s[l >= 0] >= t).astype(int), zero_division=0)
                         for s, l in zip(sm, labels)])
        if v > best:
            best_t, best = float(t), v
    return best_t


def bootstrap_ci(values, n=4000, seed=0):
    """Mean and 95 % CI of the mean, bootstrapping over videos."""
    x = np.asarray([v for v in values if not (v is None or np.isnan(v))], float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_bootstrap(a, b, n=5000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def pooled_metrics(score_lists, labels):
    """ROC-AUC / PR-AUC with all test pieces pooled (the classic classification view)."""
    y = np.concatenate([(l[l >= 0] == 1).astype(int) for l in labels])
    s = np.concatenate([np.asarray(sc, float)[l >= 0] for sc, l in zip(score_lists, labels)])
    return {"pooled_roc_auc": roc_auc_score(y, s), "pooled_pr_auc": average_precision_score(y, s),
            "pooled_pos_rate": float(y.mean())}


MAIN_METRICS = ["moment_f1", "moment_precision", "moment_recall", "roc_auc", "pr_auc", "f1", "precision",
                "recall", "balanced_acc", "mcc", "brier", "spearman", "ap15", "p_at_10pct"]
