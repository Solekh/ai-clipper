"""
Step 5 - train and compare all models, pick the best one.

Goal: find ALL viral moments in a video (not a fixed number).
  * every model scores every 10-second piece
  * pieces above the model's THRESHOLD form "moments" (neighbouring pieces are joined)
  * the threshold is tuned for every model on the VALIDATION videos (best moment F1)

Experiments (every model gets the SAME rows, the SAME videos and the SAME metrics):
  feature set A = sound + text + chat               (11 numbers per piece, 55 with neighbours)
  feature set B = A + face and movement            (18 numbers per piece, 90 with neighbours)
  models: random scores, loudest pieces (no AI), logistic regression, random forest, XGBoost,
          our MLP (PyTorch, designed and trained by us)

"Missing signal" handling (no chat / no face does NOT mean boring):
  * flags has_chat / face_visible tell the model whether a signal exists
  * a missing signal is set to 0 = "normal for this video", never "very low"
  * training copies: every training video WITH chat is added again with the chat hidden,
    every video WITH a face (set B) is added again with faces hidden
  * tested: results are split into chat / no-chat videos, and chat videos are re-tested with chat hidden

Main metric = moment F1 (precision: are our clips real moments? recall: did we find all real moments?).
Winner = best validation score = (moment F1 + AP@15) / 2. Test videos are only used for final numbers.

Outputs (results/): comparison.csv, report.md, best_model.pkl, best_model_A.pkl, best_model_B.pkl, plots

Usage:
  python train_compare.py                 # full run (3 seeds)
  python train_compare.py --quick         # fast check: 1 seed, fewer trees / epochs
  python train_compare.py --sets A        # only feature set A
"""
import argparse
import pickle
import zlib
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURE_DIR, LABEL_DIR, SPLIT_FILE, RESULTS_DIR, BEST_MODEL, FEATURE_SETS, CONTEXT
from features import normalise, add_context
from metrics import evaluate_video, tune_threshold, bootstrap_diff, smooth, find_moments, clip_range, real_moments
from mlp import MLP

warnings.filterwarnings("ignore", category=UserWarning)
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# =============================================================== data
def load_videos():
    split = pd.read_csv(SPLIT_FILE)
    videos = []
    for vid, part in zip(split.video_id, split.split):
        raw = pd.read_csv(FEATURE_DIR / f"{vid}.csv")
        lab = pd.read_csv(LABEL_DIR / f"{vid}.csv")
        n = min(len(raw), len(lab))                     # lengths can differ by one piece
        raw, lab = raw.iloc[:n].reset_index(drop=True), lab.iloc[:n].reset_index(drop=True)
        videos.append(dict(id=vid, split=part, raw=raw, heat=lab.heat.to_numpy(float),
                           label=lab.label.to_numpy(int),
                           has_chat=bool(raw.has_chat.max() > 0),
                           has_face=bool((raw.face_visible > 0.3).mean() >= 0.2)))
    return videos


def matrix(v, fset, context=CONTEXT, hide=()):
    return add_context(normalise(v["raw"], FEATURE_SETS[fset], hide), context)


def training_rows(videos, fset, context=CONTEXT, copies=True):
    """Rows for training. With copies=True, videos that HAVE chat / faces are added again
    with that signal hidden, so the model learns that a missing signal is not 'boring'."""
    Xs, ys = [], []
    for v in videos:
        variants = [()]
        if copies:
            if v["has_chat"]:
                variants.append(("chat",))
            if fset == "B" and v["has_face"]:
                variants.append(("visual",))
                if v["has_chat"]:
                    variants.append(("chat", "visual"))
        keep = v["label"] >= 0
        for hide in variants:
            Xs.append(matrix(v, fset, context, hide)[keep])
            ys.append(v["label"][keep])
    return np.vstack(Xs), np.concatenate(ys).astype(float)


class Scorer:
    """A trained model + how its inputs are built + its tuned threshold."""
    def __init__(self, model, fset, context, threshold=None, fn=None):
        self.model, self.fset, self.context, self.threshold, self.fn = model, fset, context, threshold, fn

    def scores(self, v, hide=()):
        if self.fn is not None:                                   # baselines
            return self.fn(v, hide)
        return self.model.predict_proba(matrix(v, self.fset, self.context, hide))[:, 1]

    def tune(self, val):
        self.threshold = tune_threshold([self.scores(v) for v in val], [v["label"] for v in val])
        return self


def evaluate(scorer, videos, hide=()):
    """Per-video metrics table."""
    rows = []
    for v in videos:
        m = evaluate_video(scorer.scores(v, hide), v["heat"], v["label"], scorer.threshold)
        rows.append(dict(video=v["id"], has_chat=v["has_chat"], has_face=v["has_face"], **m))
    return pd.DataFrame(rows)


def mean_ap15(scorer, videos):
    out = []
    for v in videos:
        keep = v["label"] >= 0
        top15 = v["heat"] >= np.quantile(v["heat"][keep], 0.85)
        out.append(average_precision_score(top15[keep], scorer.scores(v)[keep]))
    return float(np.mean(out))


# =============================================================== models
def fit_mlp(X, y, val, fset, context, hidden, seed, epochs, patience, pos_weight, history=None):
    net = MLP(X.shape[1], hidden=hidden, seed=seed, pos_weight=pos_weight)
    probe = Scorer(net, fset, context)
    if history is not None:
        Xv = np.vstack([matrix(v, fset, context)[v["label"] >= 0] for v in val])
        yv = np.concatenate([v["label"][v["label"] >= 0] for v in val]).astype(float)
    best, best_ap, wait = None, -1, 0
    for ep in range(1, epochs + 1):
        net.train_epoch(X, y)
        ap = mean_ap15(probe, val)
        if history is not None:
            history.append(dict(epoch=ep, train_loss=net.loss(X, y), val_loss=net.loss(Xv, yv), val_ap15=ap))
        if ap > best_ap + 1e-4:                                   # early stopping on validation AP@15
            best, best_ap, wait = net.get_state(), ap, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.set_state(best)
    net.best_epoch = ep - wait
    return net


def make_families(args, pos_weight):
    """Each family: candidate settings (tuned on validation) and a builder(setting, seed, ...)."""
    fam = {
        "Logistic regression": ([0.1, 1.0], lambda C, s, X, y, val, fset, ctx: make_pipeline(
            StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X, y)),
        "Random forest": ([5], lambda leaf, s, X, y, val, fset, ctx: RandomForestClassifier(
            n_estimators=80 if args.quick else 250, min_samples_leaf=leaf, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=s).fit(X, y)),
    }
    if XGBClassifier is not None:
        def build_xgb(depth, s, X, y, val, fset, ctx):
            Xv = np.vstack([matrix(v, fset, ctx)[v["label"] >= 0] for v in val])
            yv = np.concatenate([v["label"][v["label"] >= 0] for v in val])
            m = XGBClassifier(n_estimators=200 if args.quick else 800, learning_rate=0.05, max_depth=depth,
                              subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                              eval_metric="aucpr", early_stopping_rounds=50, tree_method="hist",
                              random_state=s, n_jobs=2)
            return m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        fam["XGBoost"] = ([3, 6], build_xgb)
    fam["Our MLP (PyTorch)"] = ([(64, 32), (128, 64)], lambda h, s, X, y, val, fset, ctx: fit_mlp(
        X, y, val, fset, ctx, h, s, 25 if args.quick else 80, 4 if args.quick else 8, pos_weight))
    return fam


def val_score(ev):
    """How models are ranked on validation: average of moment F1 (what the app does) and
    AP@15 (uses every piece, so it is less noisy on a small number of videos)."""
    return (ev.f1.mean() + ev.ap15.mean()) / 2


def finish_run(scorer, seed, val, test, fit_time=0.0):
    scorer.tune(val)
    return dict(seed=seed, scorer=scorer, val=evaluate(scorer, val), test=evaluate(scorer, test),
                test_chat_hidden=evaluate(scorer, [v for v in test if v["has_chat"]], ("chat",)), fit_time=fit_time)


def run_family(name, settings, build, fset, train, val, test, seeds, context=CONTEXT, copies=True):
    """Tune the setting on validation with the first seed, then train all seeds with it."""
    X, y = training_rows(train, fset, context, copies)
    best_setting, best_val, first = settings[0], -1, None
    if len(settings) > 1:
        for st in settings:
            sc = Scorer(build(st, seeds[0], X, y, val, fset, context), fset, context).tune(val)
            key = val_score(evaluate(sc, val))
            if key > best_val:
                best_setting, best_val, first = st, key, sc
    runs = []
    for s in seeds:
        t0 = time.time()
        sc = first if (s == seeds[0] and first is not None) else Scorer(build(best_setting, s, X, y, val, fset, context),
                                                                        fset, context)
        runs.append(finish_run(sc, s, val, test, time.time() - t0))
    return dict(name=name, fset=fset, setting=best_setting, runs=runs, context=context, copies=copies)


def res_score(res):
    return float(np.mean([val_score(r["val"]) for r in res["runs"]]))


def best_run(res):
    return max(res["runs"], key=lambda r: val_score(r["val"]))


def summarise(res):
    """One row of the comparison table: mean (and std over seeds) of video-averaged metrics."""
    def stat(key, col, subset=None):
        vals = []
        for r in res["runs"]:
            df = r[key]
            if subset is not None:
                df = df[df[subset[0]] == subset[1]]
            if len(df):
                vals.append(df[col].mean())
        return (np.mean(vals), np.std(vals)) if vals else (np.nan, np.nan)
    row = {"model": res["name"], "features": res["fset"], "setting": str(res["setting"]),
           "threshold": np.mean([r["scorer"].threshold for r in res["runs"]]),
           "val_score": res_score(res), "val_f1": stat("val", "f1")[0], "val_ap15": stat("val", "ap15")[0]}
    row["test_f1"], row["test_f1_std"] = stat("test", "f1")
    for col in ("precision", "recall", "piece_precision", "piece_recall", "n_pred", "n_real", "top3_recall", "rho", "ap15"):
        row[f"test_{col}"] = stat("test", col)[0]
    row["f1_chat_videos"] = stat("test", "f1", ("has_chat", True))[0]
    row["f1_nochat_videos"] = stat("test", "f1", ("has_chat", False))[0]
    row["f1_chat_hidden"] = stat("test_chat_hidden", "f1")[0]
    row["f1_face_videos"] = stat("test", "f1", ("has_face", True))[0]
    row["f1_noface_videos"] = stat("test", "f1", ("has_face", False))[0]
    return row


def per_video(res, col="f1"):
    """Metric per test video, averaged over seeds (for the paired bootstrap)."""
    return np.mean([r["test"][col].to_numpy() for r in res["runs"]], axis=0)


# =============================================================== plots
def make_plots(table, winner, test, mlp_histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b4b2a9"

    # 1) test moment F1 by model and feature set
    fams = list(table.model.unique())
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(fams) + 1.2))
    for fset, color, off in (("A", BLUE, -0.2), ("B", ORANGE, 0.2), ("-", GRAY, 0)):
        part = table[table.features == fset]
        ys = [fams.index(m) + off for m in part.model]
        ax.barh(ys, part.test_f1, xerr=part.test_f1_std.fillna(0), height=0.38 if fset != "-" else 0.5,
                color=color, capsize=3, label={"A": "Set A: sound + text + chat", "B": "Set B: + face & movement",
                                               "-": "Baselines"}[fset])
        for yv, val_ in zip(ys, part.test_f1):
            ax.text(val_ + 0.01, yv, f"{val_:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(fams)), fams)
    ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Moment F1 on test videos (higher = better)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "plot_test_f1.png", dpi=150); plt.close(fig)

    # 2) MLP training curves
    for fset, hist in mlp_histories.items():
        h = pd.DataFrame(hist)
        fig, ax1 = plt.subplots(figsize=(7, 3.6))
        ax1.plot(h.epoch, h.train_loss, color=BLUE, lw=2, label="training loss")
        ax1.plot(h.epoch, h.val_loss, color=ORANGE, lw=2, ls="--", label="validation loss")
        best = h.val_ap15.idxmax()
        ax1.scatter([h.epoch[best]], [h.val_loss[best]], color=ORANGE, zorder=3, s=40,
                    label=f"best epoch ({h.epoch[best]}, kept)")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("loss (lower = better)")
        ax1.legend(frameon=False, loc="upper right")
        fig.tight_layout(); fig.savefig(RESULTS_DIR / f"plot_mlp_training_{fset}.png", dpi=150); plt.close(fig)

    # 3) what happens when one signal is missing (winner model)
    sc = best_run(winner)["scorer"]
    groups = ["sound", "text", "chat"] + (["visual"] if winner["fset"] == "B" else [])
    removal = {"nothing hidden": evaluate(sc, test).f1.mean()}
    for g in groups:
        removal[f"{g} hidden"] = evaluate(sc, test, (g,)).f1.mean()
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(removal) + 1))
    ax.barh(list(removal), list(removal.values()), color=[BLUE] + [GRAY] * (len(removal) - 1), height=0.5)
    for i, val_ in enumerate(removal.values()):
        ax.text(val_ + 0.01, i, f"{val_:.2f}", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Moment F1 on test videos")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "plot_signal_removal.png", dpi=150); plt.close(fig)

    # 4) one test video: model score vs real replay curve, real moments vs found moments
    v = max(test, key=lambda x: len(real_moments(x["label"])))
    s = smooth(sc.scores(v))
    t = np.arange(len(s)) * 10 / 60
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for r in real_moments(v["label"]):
        ax.axvspan(r["first"] * 10 / 60, (r["last"] + 1) * 10 / 60, ymin=0, ymax=0.06, color="#1baf7a", lw=0)
    for m in find_moments(s, sc.threshold, v["label"] >= 0):
        a, b = clip_range(m)
        ax.axvspan(a / 60, b / 60, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(t, v["heat"], color="#898781", ls="--", lw=1.5, label="real replay curve (hidden from model)")
    ax.plot(t, s, color=BLUE, lw=2, label="model score")
    ax.axhline(sc.threshold, color=BLUE, lw=1, ls=":", label=f"threshold {sc.threshold:.2f}")
    ax.set_xlabel("minutes"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Test video {v['id']}: orange = clips we found, green bars = real moments", fontsize=10)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "plot_example_video.png", dpi=150); plt.close(fig)
    return removal


# =============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["A", "B"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = list(range(1 if args.quick else args.seeds))
    t_start = time.time()

    videos = load_videos()
    train = [v for v in videos if v["split"] == "train"]
    val = [v for v in videos if v["split"] == "val"]
    test = [v for v in videos if v["split"] == "test"]
    print(f"videos: train {len(train)}, val {len(val)}, test {len(test)}  "
          f"(with chat: {sum(v['has_chat'] for v in videos)}, with faces: {sum(v['has_face'] for v in videos)})")
    _, y_tr = training_rows(train, "A")
    pos_weight = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    families = make_families(args, pos_weight)

    # ---- baselines (thresholds tuned on validation too, so they are compared fairly)
    base = []
    for name, fn in (("Random scores", lambda v, hide: np.random.default_rng(zlib.crc32(v["id"].encode())).random(len(v["label"]))),
                     ("Loudest pieces (no AI)", lambda v, hide: (normalise(v["raw"], ["loud"], hide)[:, 0] + 5) / 10)):
        runs = [finish_run(Scorer(None, "-", 0, fn=fn), s, val, test) for s in seeds]
        base.append(dict(name=name, fset="-", setting="-", runs=runs, context=0, copies=False))

    # ---- all model families on all feature sets
    results = []
    for fset in args.sets:
        for name, (settings, build) in families.items():
            t0 = time.time()
            print(f"[set {fset}] {name} ...", end=" ", flush=True)
            res = run_family(name, settings, build, fset, train, val, test, seeds)
            results.append(res)
            row = summarise(res)
            print(f"val F1 {row['val_f1']:.2f} | test F1 {row['test_f1']:.2f} "
                  f"(P {row['test_precision']:.2f}, R {row['test_recall']:.2f})  ({time.time() - t0:.0f} s)")
    table = pd.DataFrame([summarise(r) for r in base + results])

    # ---- winner = best validation score
    winner = max(results, key=res_score)
    wrow = summarise(winner)
    print(f"\nwinner on validation: {winner['name']} with feature set {winner['fset']}")

    # ---- ablations of the winner
    ablations = []
    settings, build = families[winner["name"]]
    for label, kw in (("without missing-signal copies", dict(copies=False)),
                      ("without neighbours (1 piece only)", dict(context=0))):
        print(f"[ablation] {winner['name']} {label} ...", flush=True)
        res = run_family(winner["name"], [winner["setting"]], build, winner["fset"], train, val, test, seeds, **kw)
        res["name"] = f"{winner['name']} - {label}"
        ablations.append(res)
    table = pd.concat([table, pd.DataFrame([summarise(r) for r in ablations])], ignore_index=True)
    table.round(4).to_csv(RESULTS_DIR / "comparison.csv", index=False)

    # ---- MLP training curves (one extra run per set, with history)
    mlp_hist = {}
    for res in results:
        if res["name"].startswith("Our MLP"):
            hist = []
            X, y = training_rows(train, res["fset"])
            fit_mlp(X, y, val, res["fset"], CONTEXT, res["setting"], 0, 25 if args.quick else 80,
                    4 if args.quick else 8, pos_weight, history=hist)
            mlp_hist[res["fset"]] = hist
    removal = make_plots(table[~table.model.str.contains(" - ")], winner, test, mlp_hist)

    # ---- save: overall winner + best per feature set (with their thresholds)
    def save(res, path):
        sc = best_run(res)["scorer"]
        pickle.dump(dict(model=sc.model, name=res["name"], feature_set=res["fset"], columns=FEATURE_SETS[res["fset"]],
                         context=res["context"], setting=res["setting"], threshold=sc.threshold), open(path, "wb"))
    save(winner, BEST_MODEL)
    for fset in args.sets:
        save(max([r for r in results if r["fset"] == fset], key=res_score), RESULTS_DIR / f"best_model_{fset}.pkl")

    # ---- statistics for the report
    runner = max([r for r in results if r is not winner], key=res_score)
    d_runner = bootstrap_diff(per_video(winner), per_video(runner))
    d_loud = bootstrap_diff(per_video(winner), per_video(base[1]))
    d_sets = None
    if set(args.sets) >= {"A", "B"}:
        same = {r["fset"]: r for r in results if r["name"] == winner["name"]}
        d_sets = bootstrap_diff(per_video(same["B"]), per_video(same["A"]))
    write_report(table, winner, wrow, runner, d_runner, d_loud, d_sets, removal, videos, train, val, test,
                 pos_weight, time.time() - t_start)
    print(f"\ndone in {(time.time() - t_start) / 60:.1f} min -> {RESULTS_DIR}/report.md")


def write_report(table, winner, wrow, runner, d_runner, d_loud, d_sets, removal, videos, train, val, test,
                 pos_weight, seconds):
    f = lambda x: "-" if pd.isna(x) else f"{x:.2f}"
    n_pieces = sum(int((v["label"] >= 0).sum()) for v in videos)
    n_hl = sum(int((v["label"] == 1).sum()) for v in videos)
    n_mom = [len(real_moments(v["label"])) for v in videos]
    L = ["# AI Clipper - model comparison report\n",
         f"Run time: {seconds / 60:.1f} min. Numbers are averages over test videos (and over random seeds; "
         f"± = spread between seeds).\n", "## Dataset\n", "| | Train | Validation | Test |", "|---|---|---|---|"]
    for lab, key in (("Videos", None), ("with chat", "has_chat"), ("with faces", "has_face")):
        cnt = [len(s) if key is None else sum(v[key] for v in s) for s in (train, val, test)]
        L.append(f"| {lab} | {cnt[0]} | {cnt[1]} | {cnt[2]} |")
    L.append(f"\nPieces (10 s): {n_pieces:,}; highlight pieces (label 1): {n_hl:,} ({n_hl / max(n_pieces, 1):.1%}); "
             f"real moments per video: {np.mean(n_mom):.1f} on average (min {min(n_mom)}, max {max(n_mom)}). "
             f"Class weight for highlights: {pos_weight:.1f}.\n")
    L += ["## Comparison (test videos)\n",
          "| Model | Set | Val score | **Test moment F1** | Moment precision | Moment recall | Piece precision | Piece recall | Clips / real moments | Top-3 recall | ρ | AP@15 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        mark = " ✔" if (r.model == winner["name"] and r.features == winner["fset"]) else ""
        L.append(f"| {r.model}{mark} | {r.features} | {f(r.val_score)} | **{f(r.test_f1)}** ± {f(r.test_f1_std)} | "
                 f"{f(r.test_precision)} | {f(r.test_recall)} | {f(r.test_piece_precision)} | {f(r.test_piece_recall)} | "
                 f"{r.test_n_pred:.1f} / {r.test_n_real:.1f} | {f(r.test_top3_recall)} | {f(r.test_rho)} | {f(r.test_ap15)} |")
    L += ["\n### Robustness: videos with and without chat / faces (test moment F1)\n",
          "| Model | Set | Chat videos | No-chat videos | Chat videos, chat hidden | Face videos | No-face videos |",
          "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        L.append(f"| {r.model} | {r.features} | {f(r.f1_chat_videos)} | {f(r.f1_nochat_videos)} | {f(r.f1_chat_hidden)} | "
                 f"{f(r.f1_face_videos)} | {f(r.f1_noface_videos)} |")
    L.append("\n* **Moment precision** = share of our clips that contain a real moment (are our Shorts good?). "
             "**Moment recall** = share of real moments that one of our clips contains (did we find them all?). "
             "**Moment F1** combines both. A real moment = neighbouring label-1 pieces; our moments = neighbouring "
             "pieces above the model's threshold (tuned on validation).")
    L.append("* **Piece precision / recall**: the same per 10-second piece (classic classification view).")
    L.append("* **Clips / real moments**: how many clips the model made per video vs how many real moments there were.")
    L.append("* **Top-3 recall**: of the 3 highest replay peaks, how many our 3 best clips contain. "
             "**ρ**: Spearman correlation of score and replay curve. **AP@15**: ranking quality of the real top-15% pieces.")
    L.append("* **Val score** = (validation moment F1 + validation AP@15) / 2, used to pick the winner. "
             "'Chat hidden' = chat videos tested again with their chat removed.\n")
    L += ["## Best model\n",
          f"**{winner['name']} with feature set {winner['fset']}** "
          f"({'sound + text + chat' if winner['fset'] == 'A' else 'sound + text + chat + face & movement'}), "
          f"setting {winner['setting']}, threshold {f(wrow['threshold'])}.\n",
          f"* Chosen on **validation** videos: F1 = {f(wrow['val_f1'])}, AP@15 = {f(wrow['val_ap15'])}, "
          f"score = {f(wrow['val_score'])} - the highest of all models. Test videos were not used for this choice.",
          f"* On the unseen **test** videos: F1 = {f(wrow['test_f1'])} ± {f(wrow['test_f1_std'])} "
          f"(precision {f(wrow['test_precision'])}, recall {f(wrow['test_recall'])}); it made "
          f"{wrow['test_n_pred']:.1f} clips per video for {wrow['test_n_real']:.1f} real moments.",
          f"* vs runner-up ({runner['name']}, set {runner['fset']}): F1 difference {d_runner[0]:+.2f}, "
          f"95% interval [{d_runner[1]:+.2f}, {d_runner[2]:+.2f}] "
          f"({'reliably better' if d_runner[1] > 0 else 'not clearly different - say this honestly'}).",
          f"* vs loudest-pieces rule: {d_loud[0]:+.2f}, 95% interval [{d_loud[1]:+.2f}, {d_loud[2]:+.2f}]."]
    if d_sets is not None:
        L.append(f"* Effect of adding face & movement (same model, set B minus set A): {d_sets[0]:+.2f}, "
                 f"95% interval [{d_sets[1]:+.2f}, {d_sets[2]:+.2f}].")
    L.append(f"* Videos without chat: F1 = {f(wrow['f1_nochat_videos'])} (with chat: {f(wrow['f1_chat_videos'])}; "
             f"chat videos with chat hidden: {f(wrow['f1_chat_hidden'])}). A small drop is expected; a collapse "
             f"would mean the model treats 'no chat' as 'boring'.")
    L += ["\n**What happens when one signal is missing** (winner, test F1):\n", "| Input | F1 |", "|---|---|"]
    L += [f"| {k} | {v:.2f} |" for k, v in removal.items()]
    L.append("\n## Plots\n")
    for p in ("plot_test_f1.png", "plot_mlp_training_A.png", "plot_mlp_training_B.png",
              "plot_signal_removal.png", "plot_example_video.png"):
        if (RESULTS_DIR / p).exists():
            L.append(f"![{p}]({p})")
    open(RESULTS_DIR / "report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
