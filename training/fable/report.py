"""Benchmark report: tables, plots and the "why did the simple model win?" analysis.

  python -m fable.report --run benchmark

Reads results/<run>/{summary.csv, per_video.csv, preds__*.json, history__*.json, learning_curve.csv,
models/*.pkl} and writes results/<run>/REPORT.md + plots/*.png + benchmark_table.csv.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .metrics import paired_bootstrap, smooth, find_moments, real_moments, clip_range

BLUE, ORANGE, GREEN, GRAY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#9a988f", "#d23c3c"
FAMILY_COLOR = {"baseline": GRAY, "linear": BLUE, "kernel": "#7b4fd1", "neighbours": "#c9a200", "trees": GREEN,
                "boosting": ORANGE, "neural": RED}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    return plt


def f2(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(row, m):
    return f"{f2(row[m])} [{f2(row.get(m + '_lo', np.nan))}, {f2(row.get(m + '_hi', np.nan))}]"


# ------------------------------------------------------------------ plots
def plot_model_bars(summ, stage, protocol, out, plt):
    d = summ[(summ.stage == stage) & (summ.protocol == protocol)].sort_values("pr_auc")
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.45 * len(d) + 1.6), sharey=True)
    for ax, m, title, chance in zip(axes, ("pr_auc", "roc_auc", "moment_f1"),
                                    ("PR-AUC (chance ≈ 0.10)", "ROC-AUC (chance = 0.50)", "Moment F1"), (0.10, 0.5, None)):
        y = np.arange(len(d))
        err = np.vstack([d[m] - d[m + "_lo"], d[m + "_hi"] - d[m]]).clip(0)
        ax.barh(y, d[m], xerr=err, color=[FAMILY_COLOR.get(f, GRAY) for f in d.family], capsize=3, height=0.65)
        for yi, v, hi in zip(y, d[m], d[m + "_hi"].fillna(d[m])):
            ax.text(max(v, hi) + 0.012, yi, f"{v:.3f}", va="center", fontsize=8)
        if chance is not None:
            ax.axvline(chance, color="k", ls=":", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, min(1.08, max(0.5, d[m + "_hi"].max() + 0.14)))
    axes[0].set_yticks(np.arange(len(d)), d.model)
    fig.suptitle(f"{protocol.upper()} protocol, feature stage {stage}  (bars = mean over videos, whiskers = 95 % CI)", fontsize=10)
    fig.tight_layout()
    p = out / f"models_{protocol}_{_slug(stage)}.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p.name


def plot_stage_progression(summ, protocol, out, plt):
    d = summ[(summ.protocol == protocol) & (summ.family != "baseline")]
    stages = [s for s in C.FEATURE_STAGES if s in set(d.stage)]
    if len(stages) < 2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, m, title in zip(axes, ("pr_auc", "moment_f1"), ("PR-AUC", "Moment F1")):
        for model, g in d.groupby("model"):
            g = g.set_index("stage").reindex(stages)
            ax.plot(range(len(stages)), g[m], marker="o", label=model, color=FAMILY_COLOR.get(g.family.dropna().iloc[0], None))
            ax.fill_between(range(len(stages)), g[m + "_lo"], g[m + "_hi"], alpha=0.08,
                            color=FAMILY_COLOR.get(g.family.dropna().iloc[0], None))
        ax.set_xticks(range(len(stages)), [s.replace("_", "\n", 1) for s in stages], fontsize=8)
        ax.set_title(f"{title} as features are added ({protocol})", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = out / f"stage_progression_{protocol}.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p.name


def plot_curves(run_dir, stage, videos_labels, out, plt, models):
    """Pooled PR and ROC curves on the fixed test videos."""
    from sklearn.metrics import precision_recall_curve, roc_curve, auc
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    drawn = 0
    for model in models:
        p = run_dir / f"preds__{_slug(stage)}__{_slug(model)}.json"
        if not p.exists():
            continue
        preds = json.load(open(p))
        seed0 = preds[sorted(preds)[0]]
        ys, ss = [], []
        for vid, sc in seed0.items():
            lab = videos_labels.get(vid)
            if lab is None:
                continue
            keep = lab >= 0
            ys.append((lab[keep] == 1).astype(int)); ss.append(np.asarray(sc)[keep])
        if not ys:
            continue
        y, s = np.concatenate(ys), np.concatenate(ss)
        pr, rc, _ = precision_recall_curve(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        a1.plot(rc, pr, label=f"{model} (AP {auc(rc, pr):.3f})", lw=1.6)
        a2.plot(fpr, tpr, label=f"{model} (AUC {auc(fpr, tpr):.3f})", lw=1.6)
        drawn += 1
    if not drawn:
        plt.close(fig); return None
    a1.axhline(y.mean(), color="k", ls=":", lw=1, label=f"chance ({y.mean():.2f})")
    a2.plot([0, 1], [0, 1], color="k", ls=":", lw=1)
    a1.set_xlabel("recall"); a1.set_ylabel("precision"); a1.set_title("Precision-recall (test pieces, pooled)", fontsize=10)
    a2.set_xlabel("false positive rate"); a2.set_ylabel("true positive rate"); a2.set_title("ROC (test pieces, pooled)", fontsize=10)
    a1.legend(frameon=False, fontsize=7); a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    p = out / f"curves_{_slug(stage)}.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p.name


def plot_per_video(per_video, stage, protocol, out, plt):
    role = "cv_test" if protocol == "cv" else "test"
    d = per_video[(per_video.stage == stage) & (per_video.protocol == protocol) & (per_video.split_role == role)]
    if d.empty:
        return None
    agg = d.groupby(["model", "video"]).pr_auc.mean().reset_index()
    order = agg.groupby("model").pr_auc.median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(order) + 1.5))
    ax.boxplot([agg[agg.model == m].pr_auc.to_numpy() for m in order], orientation="horizontal", tick_labels=order, widths=0.6,
               showmeans=True, meanprops=dict(marker="D", markerfacecolor=ORANGE, markeredgecolor=ORANGE, markersize=4))
    ax.axvline(0.10, color="k", ls=":", lw=1)
    ax.set_xlabel(f"PR-AUC per {role.replace('_', ' ')} video (dotted line = chance)")
    ax.set_title(f"Spread over videos, {protocol}, {stage}", fontsize=10)
    fig.tight_layout()
    p = out / f"per_video_{protocol}_{_slug(stage)}.png"
    fig.savefig(p, dpi=150); plt.close(fig)
    return p.name


def plot_histories(run_dir, out, plt):
    names = []
    for p in sorted(run_dir.glob("history__*.json")):
        hist = json.load(open(p))
        if not hist:
            continue
        h = pd.DataFrame(hist[sorted(hist)[0]])
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(h.epoch, h.train_loss, color=BLUE, lw=2, label="training loss")
        if "val_loss" in h:
            ax.plot(h.epoch, h.val_loss, color=ORANGE, lw=2, ls="--", label="validation loss")
        ax2 = ax.twinx()
        if "val_pr_auc" in h:
            ax2.plot(h.epoch, h.val_pr_auc, color=GREEN, lw=1.5, label="validation PR-AUC")
            best = h.val_pr_auc.idxmax()
            ax2.scatter([h.epoch[best]], [h.val_pr_auc[best]], color=GREEN, s=40, zorder=3, label=f"best epoch {h.epoch[best]} (kept)")
        ax2.set_ylabel("PR-AUC"); ax2.spines["right"].set_visible(True)
        ax.set_xlabel("epoch"); ax.set_ylabel("loss")
        title = p.stem.replace("history__", "").replace("__", "  |  ")
        ax.set_title(title, fontsize=9)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="center right")
        fig.tight_layout()
        name = f"training_{p.stem.replace('history__', '')}.png"
        fig.savefig(out / name, dpi=150); plt.close(fig)
        names.append(name)
    return names


def plot_importances(run_dir, stage, out, plt, top=25):
    names = []
    for model in ("XGBoost", "Logistic regression", "Random forest"):
        p = run_dir / "models" / f"{_slug(stage)}__{_slug(model)}.pkl"
        if not p.exists():
            continue
        try:
            d = pickle.load(open(p, "rb"))
        except Exception:
            continue
        if not d.get("importances"):
            continue
        imp = pd.Series(d["importances"], index=d["feature_names"]).sort_values(ascending=False)[:top]
        fig, ax = plt.subplots(figsize=(7, 0.28 * len(imp) + 1))
        ax.barh(range(len(imp)), imp.values[::-1], color=FAMILY_COLOR["boosting" if "XGB" in model else "linear"])
        ax.set_yticks(range(len(imp)), imp.index[::-1], fontsize=8)
        ax.set_title(f"{model}: top-{top} inputs ({'gain' if 'XGB' in model or 'forest' in model else '|coef|'}), {stage}", fontsize=9)
        fig.tight_layout()
        name = f"importance_{_slug(model)}_{_slug(stage)}.png"
        fig.savefig(out / name, dpi=150); plt.close(fig)
        names.append(name)
    return names


def plot_learning_curve(run_dir, out, plt):
    p = run_dir / "learning_curve.csv"
    if not p.exists():
        return None
    lc = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m, title in zip(axes, ("test_pr_auc", "test_moment_f1"), ("test PR-AUC", "test moment F1")):
        for model, g in lc.groupby("model"):
            gg = g.groupby("n_train_videos")[m].agg(["mean", "std"]).reset_index()
            ax.errorbar(gg.n_train_videos, gg["mean"], yerr=gg["std"].fillna(0), marker="o", capsize=3, label=model)
            if m == "test_pr_auc":
                gt = g.groupby("n_train_videos").train_pr_auc.mean()
                ax.plot(gt.index, gt.values, ls=":", color=ax.lines[-1].get_color(), alpha=0.7)
        ax.set_xlabel("training videos"); ax.set_title(f"{title} vs training-set size (dotted = on training rows)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150); plt.close(fig)
    return "learning_curve.png"


def plot_example(run_dir, stage, model, videos, out, plt):
    p = run_dir / f"preds__{_slug(stage)}__{_slug(model)}.json"
    mp = run_dir / "models" / f"{_slug(stage)}__{_slug(model)}.pkl"
    if not p.exists():
        return None
    preds = json.load(open(p))
    seed0 = preds[sorted(preds)[0]]
    thr = None
    if mp.exists():
        try:
            thr = pickle.load(open(mp, "rb"))["threshold"]
        except Exception:
            thr = None
    vids = {v["id"]: v for v in videos}
    cands = [vid for vid in seed0 if vid in vids]
    if not cands:
        return None
    vid = max(cands, key=lambda i: len(real_moments(vids[i]["label"])))
    v = vids[vid]
    s = smooth(np.asarray(seed0[vid]))
    thr = thr if thr is not None else float(np.quantile(s, 0.9))
    t = np.arange(len(s)) * C.PIECE_SEC / 60
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for r in real_moments(v["label"]):
        ax.axvspan(r["first"] * C.PIECE_SEC / 60, (r["last"] + 1) * C.PIECE_SEC / 60, ymin=0, ymax=0.06, color=GREEN, lw=0)
    for m in find_moments(s, thr, v["label"] >= 0):
        a, b = clip_range(m)
        ax.axvspan(a / 60, b / 60, color=ORANGE, alpha=0.2, lw=0)
    ax.plot(t, v["heat"], color=GRAY, ls="--", lw=1.4, label="real replay curve (never shown to the model)")
    ax.plot(t, s, color=BLUE, lw=1.8, label=f"{model} score (smoothed)")
    ax.axhline(thr, color=BLUE, ls=":", lw=1, label=f"threshold {thr:.2f}")
    ax.set_xlabel("minutes"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Test video {vid}: orange = clips we would cut, green = real most-replayed moments", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "example_video.png", dpi=150); plt.close(fig)
    return "example_video.png"


def _slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


# ------------------------------------------------------------------ analysis text
def why_simple_wins(summ, per_video, stage, protocol, meta):
    """Evidence-based paragraphs on Logistic Regression / XGBoost vs the neural networks."""
    d = summ[(summ.stage == stage) & (summ.protocol == protocol) & (summ.family != "baseline")].set_index("model")
    if d.empty:
        return ["No results for this stage."]
    best = d.pr_auc.idxmax()
    lines = []
    fixed = summ[(summ.stage == stage) & (summ.protocol == "fixed")].set_index("model")

    def get(m, c):
        v = d.loc[m, c] if (m in d.index and c in d) else np.nan
        if (v is None or pd.isna(v)) and m in fixed.index and c in fixed:
            v = fixed.loc[m, c]                     # n_params / best_epoch are only recorded in the fixed run
        return np.nan if v is None or pd.isna(v) else float(v)
    lr, xgb = "Logistic regression", "XGBoost"
    nn_models = [m for m in d.index if d.loc[m, "family"] == "neural"]
    best_nn = max(nn_models, key=lambda m: d.loc[m, "pr_auc"]) if nn_models else None
    n_rows = meta.get("n_rows_train", np.nan)
    n_in = int(d.n_inputs.iloc[0])

    lines.append(f"**Best model by PR-AUC ({protocol}, {stage}): {best}** with PR-AUC {f2(d.loc[best, 'pr_auc'])} "
                 f"[{f2(d.loc[best, 'pr_auc_lo'])}, {f2(d.loc[best, 'pr_auc_hi'])}], ROC-AUC {f2(d.loc[best, 'roc_auc'])}, "
                 f"moment F1 {f2(d.loc[best, 'moment_f1'])}.")
    # paired comparisons on the same videos
    role = "cv_test" if protocol == "cv" else "test"
    pv = per_video[(per_video.stage == stage) & (per_video.protocol == protocol) & (per_video.split_role == role)]
    piv = pv.groupby(["model", "video"]).pr_auc.mean().unstack(0)
    pairs = [(lr, best_nn), (xgb, best_nn), (lr, xgb)]
    for a, b in pairs:
        if a in piv and b in piv and a != b:
            diff, lo, hi = paired_bootstrap(piv[a].to_numpy(), piv[b].to_numpy())
            verdict = ("reliably better" if lo > 0 else "reliably worse" if hi < 0 else "NOT distinguishable on this many videos")
            lines.append(f"* {a} − {b}: ΔPR-AUC {diff:+.3f}, 95 % CI [{lo:+.3f}, {hi:+.3f}] → {a} is {verdict}.")
    lines.append("")
    lines.append("**Why a simple model can match or beat the networks here**")
    ratio = (n_rows / n_in) if n_rows == n_rows and n_in else np.nan
    lines.append(f"1. *Dataset size vs dimensionality*: ~{n_rows:,.0f} training rows (after hidden-signal copies) and "
                 f"{n_in} inputs → ~{ratio:,.0f} rows per input, but only **{meta.get('n_train', '?')} independent videos**. "
                 f"Rows inside a video are strongly correlated (10-second neighbours share the same speaker, topic and "
                 f"loudness), so the *effective* sample size is far smaller than the row count suggests. "
                 f"Low-capacity models (LR: {n_in + 1} parameters) have less to over-fit than an MLP with "
                 f"{get('MLP (PyTorch, GPU)', 'n_params'):,.0f} parameters.")
    gaps = {m: get(m, "train_pr_auc") - get(m, "pr_auc") for m in d.index if not np.isnan(get(m, "train_pr_auc"))}
    if gaps:
        g_txt = ", ".join(f"{m}: {get(m, 'train_pr_auc'):.2f} → {get(m, 'pr_auc'):.2f} (gap {g:+.2f})" for m, g in
                          sorted(gaps.items(), key=lambda kv: -kv[1]))
        lines.append(f"2. *Over-fitting (train PR-AUC → test PR-AUC)*: {g_txt}. A large gap with no test gain is "
                     f"memorisation of training videos, not learning.")
    if lr in d.index:
        lin_share = get(lr, "roc_auc") - 0.5
        best_share = d.roc_auc.max() - 0.5
        lines.append(f"3. *Linear separability*: the linear model already captures "
                     f"{(lin_share / best_share * 100 if best_share > 0 else 0):.0f} % of the ROC-AUC lift above chance "
                     f"achieved by the best model ({get(lr, 'roc_auc'):.3f} vs {d.roc_auc.max():.3f}). Per-video z-scoring "
                     f"plus the ±2 context window already *linearises* most of the signal (\"louder, faster, more laughter "
                     f"than this video's normal\"), so there is little non-linear structure left for deep models to exploit.")
    lines.append("4. *Label noise*: the target is YouTube's replay heat-map thresholded at the top 10 %. Pieces at rank 9-11 % "
                 "are near-identical but get opposite labels, and replay behaviour depends on things no audio/visual "
                 "feature can see (thumbnail, title, external links). This caps every model's achievable PR-AUC and "
                 "favours smooth, well-regularised decision functions.")
    lines.append(f"5. *Class imbalance + per-video evaluation*: with ~{meta.get('pos_per_video', 40):.0f} positives per video, a handful of pieces decide "
                 "each video's score; the CIs above show how wide that uncertainty still is. The sequence model and the "
                 "larger MLPs should be re-evaluated once the next 100-video batches arrive (see the learning curve).")
    if best_nn:
        lines.append(f"6. *Where the networks stand*: best neural model = {best_nn} (PR-AUC {f2(get(best_nn, 'pr_auc'))}, "
                     f"best epoch ≈ {get(best_nn, 'best_epoch'):.0f}). Early stopping on validation PR-AUC, dropout, weight "
                     f"decay and label smoothing are already applied; the remaining gap (if any) is data, not optimisation.")
    return lines


# ------------------------------------------------------------------ report
def build(run_name="benchmark"):
    plt = _plt()
    run_dir = C.RESULTS_DIR / run_name
    out = run_dir / "plots"
    out.mkdir(exist_ok=True, parents=True)
    summ = pd.read_csv(run_dir / "summary.csv")
    per_video = pd.read_csv(run_dir / "per_video.csv")
    metas = sorted(run_dir.glob("meta_*.json"))
    meta, all_stages = {}, {}
    for mp in metas:
        m = json.load(open(mp))
        all_stages.update(m.get("stages", {}))
        meta.update(m)
    meta["stages"] = all_stages
    from .data import load_videos, by_split
    try:
        videos = load_videos()
    except Exception:
        videos = []
    labels = {v["id"]: v["label"] for v in videos}
    train, val, test = by_split(videos) if videos else ([], [], [])
    from .features import training_rows
    if train:
        stage_rows = {s: len(training_rows(train, s)[1]) for s in summ.stage.unique()}
    else:
        stage_rows = {}

    stages = [s for s in C.FEATURE_STAGES if s in set(summ.stage)]
    final = stages[-1] if stages else C.FINAL_STAGE
    protocols = [p for p in ("cv", "fixed") if p in set(summ.protocol)]
    main_protocol = protocols[0]
    meta["n_rows_train"] = stage_rows.get(final, np.nan)
    if videos:
        meta["pos_per_video"] = float(np.mean([(v["label"] == 1).sum() for v in videos]))

    # ---------------- plots
    plots = {}
    for pr in protocols:
        plots[f"bars_{pr}"] = plot_model_bars(summ, final, pr, out, plt)
        plots[f"prog_{pr}"] = plot_stage_progression(summ, pr, out, plt)
        plots[f"pv_{pr}"] = plot_per_video(per_video, final, pr, out, plt)
    top_models = summ[(summ.stage == final) & (summ.protocol == main_protocol)].sort_values("pr_auc", ascending=False).model.tolist()
    plots["curves"] = plot_curves(run_dir, final, labels, out, plt, [m for m in top_models if m != "Random scores"][:7])
    plots["hist"] = plot_histories(run_dir, out, plt)
    plots["imp"] = plot_importances(run_dir, final, out, plt)
    plots["lc"] = plot_learning_curve(run_dir, out, plt)
    best_fixed = summ[(summ.stage == final) & (summ.protocol == "fixed") & (summ.family != "baseline")]
    if len(best_fixed) and videos:
        bm = best_fixed.sort_values("val_pr_auc" if "val_pr_auc" in best_fixed else "pr_auc", ascending=False).model.iloc[0]
        plots["example"] = plot_example(run_dir, final, bm, test, out, plt)

    # ---------------- tables
    cols = ["model", "family", "n_inputs", "setting", "pr_auc", "roc_auc", "moment_f1", "moment_precision", "moment_recall",
            "f1", "precision", "recall", "balanced_acc", "mcc", "brier", "spearman", "ap15", "p_at_10pct",
            "train_pr_auc", "fit_seconds", "n_params", "threshold"]
    summ_out = summ[["protocol", "stage"] + [c for c in cols if c in summ]].copy()
    summ_out.round(4).to_csv(run_dir / "benchmark_table.csv", index=False)

    L = [f"# AI_FABLE benchmark report — run `{run_name}`", ""]
    L.append(f"Generated from `{run_dir}`. Device used for training: `{meta.get('device', '?').splitlines()[0]}`. "
             f"Seeds: {meta.get('seeds', '?')}. {'QUICK MODE (small models, 1 seed) — numbers are a smoke test only.' if meta.get('quick') else ''}")
    L += ["", "## 1. Dataset", ""]
    if videos:
        n_pieces = sum(int((v["label"] >= 0).sum()) for v in videos)
        n_pos = sum(int((v["label"] == 1).sum()) for v in videos)
        n_mom = [len(real_moments(v["label"])) for v in videos]
        L.append(f"| | Train | Validation | Test | Total |\n|---|---|---|---|---|")
        for lab, key in (("Videos", None), ("with chat", "has_chat"), ("with faces", "has_face")):
            cnt = [len(s) if key is None else sum(v[key] for v in s) for s in (train, val, test, videos)]
            L.append(f"| {lab} | {cnt[0]} | {cnt[1]} | {cnt[2]} | {cnt[3]} |")
        cnt = [sum(int((v["label"] >= 0).sum()) for v in s) for s in (train, val, test, videos)]
        L.append(f"| usable 10-s pieces | {cnt[0]:,} | {cnt[1]:,} | {cnt[2]:,} | {cnt[3]:,} |")
        L.append(f"\nHighlight pieces (label 1): {n_pos:,} = {n_pos / n_pieces:.1%} of usable pieces (by construction: top 10 % "
                 f"replay per video). Real moments per video: {np.mean(n_mom):.1f} (min {min(n_mom)}, max {max(n_mom)}). "
                 f"Chance level: PR-AUC ≈ {n_pos / n_pieces:.2f}, ROC-AUC = 0.50, P@10 % ≈ 0.10.")
    L.append(f"\nFeature stages (inputs per piece): " + ", ".join(f"`{s}` = {meta.get('stages', {}).get(s, '?')}" for s in stages))
    L += ["", "## 2. Evaluation protocol", "",
          "* **fixed** – frozen 80/10/10 video-level, channel-grouped split. Hyper-parameters and the decision threshold are "
          "chosen on the validation videos; test videos are used once.",
          f"* **cv** – channel-grouped {meta.get('folds', C.CV_FOLDS)}-fold cross-validation over all videos (inner validation "
          "split for early stopping / threshold). Each video is a test video once → the headline numbers. With only a "
          "handful of fixed test videos the fixed-split numbers alone would be dominated by which 5 videos landed in the test set.",
          "* Every metric is computed **per video**, then averaged (a 90-minute video does not outweigh a 20-minute one); "
          "`[lo, hi]` = 95 % bootstrap CI over videos. Stochastic models are averaged over seeds.",
          "* Metrics: **PR-AUC** (threshold-free, the right metric for a 10 % positive class), ROC-AUC, piece F1 / precision / "
          "recall / balanced accuracy / MCC at the tuned threshold, Brier score, Spearman ρ vs the replay curve, AP@15, P@10 %, "
          "and **moment precision / recall / F1** (would the Shorts we cut contain a real most-replayed moment?).", ""]

    for pr in protocols:
        L += [f"## 3{'a' if pr == protocols[0] else 'b'}. Benchmark — {pr.upper()} protocol, final stage `{final}`", ""]
        d = summ[(summ.stage == final) & (summ.protocol == pr)].sort_values("pr_auc", ascending=False)
        L.append("| Model | Family | PR-AUC [95 % CI] | ROC-AUC [95 % CI] | Moment F1 [95 % CI] | Moment P / R | Piece F1 | Bal. acc | MCC | Brier | ρ | P@10 % | train PR-AUC | fit s | params |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            mark = " **★**" if r.model == d.model.iloc[0] else ""
            L.append(f"| {r.model}{mark} | {r.family} | {ci(r, 'pr_auc')} | {ci(r, 'roc_auc')} | {ci(r, 'moment_f1')} | "
                     f"{f2(r.moment_precision)} / {f2(r.moment_recall)} | {f2(r.f1)} | {f2(r.balanced_acc)} | {f2(r.mcc)} | "
                     f"{f2(r.brier)} | {f2(r.spearman)} | {f2(r.p_at_10pct)} | {f2(r.get('train_pr_auc', np.nan))} | "
                     f"{f2(r.get('fit_seconds', np.nan))} | {'-' if pd.isna(r.get('n_params', np.nan)) else f'{int(r.n_params):,}'} |")
        if plots.get(f"bars_{pr}"):
            L += ["", f"![models]({'plots/' + plots[f'bars_{pr}']})"]
        if plots.get(f"pv_{pr}"):
            L += ["", f"![per video]({'plots/' + plots[f'pv_{pr}']})"]
        L.append("")

    L += ["## 4. Incremental feature engineering (each stage adds to the previous one)", ""]
    for pr in protocols:
        d = summ[(summ.protocol == pr) & (summ.family != "baseline")]
        if d.stage.nunique() < 2:
            continue
        models = d.model.unique()
        L.append(f"**{pr.upper()}** — PR-AUC (Δ vs previous stage):\n")
        L.append("| Stage | inputs | " + " | ".join(models) + " |")
        L.append("|---|---|" + "---|" * len(models))
        prev = {}
        for s in stages:
            ds = d[d.stage == s].set_index("model")
            if ds.empty:
                continue
            cells = []
            for m in models:
                if m in ds.index:
                    v = ds.loc[m, "pr_auc"]
                    cells.append(f"{v:.3f} ({v - prev[m]:+.3f})" if m in prev else f"{v:.3f}")
                    prev[m] = v
                else:
                    cells.append("-")
            L.append(f"| {s} | {int(ds.n_inputs.iloc[0])} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("Moment F1 per stage:\n")
        L.append("| Stage | " + " | ".join(models) + " |")
        L.append("|---|" + "---|" * len(models))
        for s in stages:
            ds = d[d.stage == s].set_index("model")
            if ds.empty:
                continue
            L.append(f"| {s} | " + " | ".join(f"{ds.loc[m, 'moment_f1']:.3f}" if m in ds.index else "-" for m in models) + " |")
        L.append("")
        if plots.get(f"prog_{pr}"):
            L += [f"![stages]({'plots/' + plots[f'prog_{pr}']})", ""]

    L += ["## 5. Robustness (fixed test videos, moment F1)", ""]
    d = summ[(summ.stage == final) & (summ.protocol == "fixed")]
    if len(d):
        L.append("| Model | chat videos | no-chat videos | chat videos, chat hidden | face videos | no-face videos |")
        L.append("|---|---|---|---|---|---|")
        for _, r in d.sort_values("pr_auc", ascending=False).iterrows():
            L.append(f"| {r.model} | {f2(r.get('moment_f1_chat'))} | {f2(r.get('moment_f1_nochat'))} | "
                     f"{f2(r.get('test_chat_hidden_moment_f1'))} | {f2(r.get('moment_f1_face'))} | {f2(r.get('moment_f1_noface'))} |")
        L.append("\nA collapse in the 'chat hidden' column would mean the model treats *no chat* as *boring*; small drops are expected.")
    L.append("")

    L += ["## 6. Which model is best — and does Logistic Regression / XGBoost beat the networks?", ""]
    L += why_simple_wins(summ, per_video, final, main_protocol, meta)
    if plots.get("curves"):
        L += ["", f"![curves]({'plots/' + plots['curves']})"]
    if plots.get("lc"):
        L += ["", "### Learning curve (what to expect from the next 100-video batches)", "",
              f"![learning curve]({'plots/' + plots['lc']})", "",
              "If the test curve is still rising at 100 % of the current training videos, more data is the most valuable "
              "next step; a widening dotted/solid gap means a model memorises rather than generalises."]
    if plots.get("imp"):
        L += ["", "### What the models look at", ""] + [f"![imp](plots/{n})" for n in plots["imp"]]
    if plots.get("hist"):
        L += ["", "### Neural-network training curves", ""] + [f"![train](plots/{n})" for n in plots["hist"]]
    if plots.get("example"):
        L += ["", "### One test video end-to-end", "", f"![example](plots/{plots['example']})"]
    L += ["", "## 7. Files", "",
          "* `benchmark_table.csv` – every number in this report; `summary.csv` – with CIs; `per_video.csv` – per video × model × seed × fold",
          "* `models/*.pkl` – trained models of the fixed protocol (first seed) with threshold and feature names",
          "* `preds__*.json` – test-video scores; `history__*.json` – NN training curves; `learning_curve.csv`", ""]
    (run_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report -> {run_dir / 'REPORT.md'}  ({len([p for p in out.glob('*.png')])} plots in {out})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="benchmark")
    args = ap.parse_args(argv)
    build(args.run)


if __name__ == "__main__":
    main()
