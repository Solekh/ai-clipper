"""Train and benchmark every model on every feature stage.

Protocols
  fixed : the frozen 80 / 10 / 10 video split. Hyper-parameters and the decision threshold are
          chosen on the 10 % validation videos; the 10 % test videos are touched once, at the end.
  cv    : channel-grouped 5-fold cross-validation over ALL videos (each fold keeps an inner
          validation set for early stopping / threshold). Every video is a test video exactly once,
          which is what makes the numbers trustworthy with only 50 videos.

Usage
  python -m fable.train --quick                                 # smoke test, 1 seed, small models
  python -m fable.train --stages all --models LR XGB MLP        # feature-stage sweep
  python -m fable.train --stages S4 S5 --models all --seeds 3   # full zoo on the final stages
  python -m fable.train --learning-curve                        # how metrics grow with #videos
Results go to results/<run>/ (default run name: "benchmark"); run `python -m fable.report` after.
"""
import argparse
import json
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import load_videos, by_split
from .features import stage_matrix, training_rows, stage_n_inputs, feature_names, normalise
from .metrics import evaluate_video, tune_threshold, pooled_metrics, MAIN_METRICS
from .models import registry
from .splits import grouped_folds

ALIASES = {"LR": "Logistic regression", "LSVM": "Linear SVM", "SVM": "RBF SVM", "KNN": "k-NN", "RF": "Random forest",
           "ET": "Extra trees", "XGB": "XGBoost", "LGB": "LightGBM", "MLP": "MLP (PyTorch, GPU)",
           "GRU": "BiGRU sequence net (PyTorch, GPU)", "RANDOM": "Random scores", "LOUD": "Loudest pieces (rule)"}


# ------------------------------------------------------------------ scoring wrapper
def seq_input(v, stage, hide=()):
    """Sequence nets get the per-piece normalised features of the stage (no fixed context window:
    the network learns its own) plus the relative position in the video."""
    groups, _, _ = C.FEATURE_STAGES[stage]
    cols = [c for g in groups for c in C.GROUPS[g]]
    Z = normalise(v["raw"], cols, hide)
    pos = np.linspace(0, 1, len(Z), dtype=np.float32)[:, None]
    return np.hstack([Z, pos])


class Scorer:
    def __init__(self, spec, model, stage, threshold=None):
        self.spec, self.model, self.stage, self.threshold = spec, model, stage, threshold

    def scores(self, v, hide=()):
        if self.spec.kind == "baseline":
            if self.spec.name == "Random scores":
                return np.random.default_rng(zlib.crc32(v["id"].encode())).random(len(v["label"]))
            return (normalise(v["raw"], ["loud"], hide)[:, 0] + 5) / 10
        if self.spec.kind == "seq":
            return self.model.predict_video(seq_input(v, self.stage, hide))
        return self.model.predict_proba(stage_matrix(v, self.stage, hide))[:, 1]

    def tune(self, val):
        self.threshold = tune_threshold([self.scores(v) for v in val], [v["label"] for v in val])
        return self

    def evaluate(self, videos, hide=()):
        rows = []
        for v in videos:
            m = evaluate_video(self.scores(v, hide), v["heat"], v["label"], self.threshold)
            rows.append(dict(video=v["id"], has_chat=v["has_chat"], has_face=v["has_face"], **m))
        return pd.DataFrame(rows)


def val_objective(ev):
    """How a setting / model is ranked on validation videos: moment F1 (the app) and PR-AUC
    (threshold-free, uses every piece, so it is stable on few videos)."""
    return float((ev.moment_f1.mean() + ev.pr_auc.mean()) / 2)


# ------------------------------------------------------------------ fitting
def fit_one(spec, setting, seed, stage, train, val, pos_weight, quick, copies=True):
    t0 = time.time()
    if spec.kind == "baseline":
        return Scorer(spec, None, stage), 0.0, {}
    if spec.kind == "seq":
        n_in = seq_input(train[0], stage).shape[1]
        model = spec.build(setting, seed, n_in, pos_weight, quick)
        tr = [(seq_input(v, stage), v["label"]) for v in train]
        if copies:
            groups = C.FEATURE_STAGES[stage][0]
            for v in train:
                if v["has_chat"] and "chat" in groups:
                    tr.append((seq_input(v, stage, ("chat",)), v["label"]))
                if v["has_face"] and "visual" in groups:
                    tr.append((seq_input(v, stage, ("visual",)), v["label"]))
        model.fit(tr, [(seq_input(v, stage), v["label"]) for v in val])
    else:
        X, y, _ = training_rows(train, stage, copies)
        Xv, yv, _ = training_rows(val, stage, copies=False)
        model = spec.build(setting, seed, X.shape[1], pos_weight, quick)
        model.fit(X, y, Xv, yv)
    info = {"fit_seconds": time.time() - t0}
    if hasattr(model, "n_weights"):
        info["n_params"] = model.n_weights
        info["best_epoch"] = model.best_epoch
        info["history"] = model.history
    elif hasattr(model, "est"):
        est = model.est[-1] if hasattr(model.est, "steps") else model.est
        if hasattr(est, "best_iteration") and est.best_iteration is not None:
            info["best_iteration"] = int(est.best_iteration)
    return Scorer(spec, model, stage), info["fit_seconds"], info


def train_metrics(scorer, train):
    """Pooled PR/ROC-AUC on the training videos (to measure the train-test gap = overfitting)."""
    pm = pooled_metrics([scorer.scores(v) for v in train], [v["label"] for v in train])
    return {"train_pr_auc": pm["pooled_pr_auc"], "train_roc_auc": pm["pooled_roc_auc"]}


def choose_setting(spec, stage, train, val, pos_weight, quick, seed=0):
    best, best_obj, best_sc = None, -1, None
    for st in spec.candidates(quick):
        sc, _, _ = fit_one(spec, st, seed, stage, train, val, pos_weight, quick)
        sc.tune(val)
        obj = val_objective(sc.evaluate(val))
        if obj > best_obj:
            best, best_obj, best_sc = st, obj, sc
    return best, best_sc


# ------------------------------------------------------------------ protocols
def run_fixed(spec, stage, videos, seeds, pos_weight, quick, run_dir, keep_models=True):
    train, val, test = by_split(videos)
    setting, first = choose_setting(spec, stage, train, val, pos_weight, quick, seeds[0])
    per_video, summary_extra, histories, preds = [], [], {}, {}
    for s in seeds:
        if s == seeds[0]:
            sc, t_fit, info = first, np.nan, {}
            if spec.kind != "baseline":
                sc, t_fit, info = fit_one(spec, setting, s, stage, train, val, pos_weight, quick)
                sc.tune(val)
        else:
            sc, t_fit, info = fit_one(spec, setting, s, stage, train, val, pos_weight, quick)
            sc.tune(val)
        ev_val, ev_test = sc.evaluate(val), sc.evaluate(test)
        ev_test["split_role"], ev_val["split_role"] = "test", "val"
        hidden = sc.evaluate([v for v in test if v["has_chat"]], ("chat",))
        hidden["split_role"] = "test_chat_hidden"
        for ev in (ev_val, ev_test, hidden):
            ev["seed"], ev["fold"] = s, -1
            per_video.append(ev)
        tm = train_metrics(sc, train) if spec.kind != "baseline" else {}
        pm = pooled_metrics([sc.scores(v) for v in test], [v["label"] for v in test])
        summary_extra.append(dict(seed=s, threshold=sc.threshold, fit_seconds=t_fit, **tm, **pm,
                                  n_params=info.get("n_params", np.nan), best_epoch=info.get("best_epoch", np.nan),
                                  best_iteration=info.get("best_iteration", np.nan)))
        if "history" in info:
            histories[s] = info["history"]
        preds[s] = {v["id"]: sc.scores(v).tolist() for v in test}
        if s == seeds[0] and keep_models and spec.kind != "baseline":
            mdir = run_dir / "models"
            mdir.mkdir(exist_ok=True)
            imp = sc.model.importances() if hasattr(sc.model, "importances") else None
            with open(mdir / f"{_slug(stage)}__{_slug(spec.name)}.pkl", "wb") as f:
                pickle.dump(dict(model=sc.model, name=spec.name, kind=spec.kind, stage=stage, setting=setting,
                                 threshold=sc.threshold, feature_names=feature_names(stage),
                                 importances=None if imp is None else imp.tolist()), f)
    return dict(setting=setting, per_video=pd.concat(per_video, ignore_index=True), extra=pd.DataFrame(summary_extra),
                histories=histories, preds=preds)


def run_cv(spec, stage, videos, setting, seeds, pos_weight, quick, n_folds):
    per_video, extra = [], []
    for k, (train, val, test) in enumerate(grouped_folds(videos, n_folds)):
        for s in seeds:
            sc, t_fit, info = fit_one(spec, setting, s, stage, train, val, pos_weight, quick)
            sc.tune(val)
            ev = sc.evaluate(test)
            ev["split_role"], ev["seed"], ev["fold"] = "cv_test", s, k
            per_video.append(ev)
            tm = train_metrics(sc, train) if spec.kind != "baseline" else {}
            extra.append(dict(seed=s, fold=k, threshold=sc.threshold, fit_seconds=t_fit, **tm))
    return dict(per_video=pd.concat(per_video, ignore_index=True), extra=pd.DataFrame(extra))


# ------------------------------------------------------------------ bookkeeping
def _slug(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def summarise(per_video, role):
    df = per_video[per_video.split_role == role]
    if df.empty:
        return {}
    # average over seeds per video first, then over videos (each video counts once)
    agg = df.groupby("video")[MAIN_METRICS + ["n_pred", "n_real"]].mean()
    out = {}
    from .metrics import bootstrap_ci
    for m in MAIN_METRICS + ["n_pred", "n_real"]:
        mean, lo, hi = bootstrap_ci(agg[m])
        out[f"{m}"], out[f"{m}_lo"], out[f"{m}_hi"] = mean, lo, hi
    # seed spread of the headline metrics
    by_seed = df.groupby("seed")[["moment_f1", "pr_auc"]].mean()
    out["moment_f1_seed_std"], out["pr_auc_seed_std"] = float(by_seed.moment_f1.std(ddof=0)), float(by_seed.pr_auc.std(ddof=0))
    out["n_videos"] = int(agg.shape[0])
    for flag, label in (("has_chat", "chat"), ("has_face", "face")):
        for val_, suffix in ((True, label), (False, "no" + label)):
            sub = df[df[flag] == val_]
            out[f"moment_f1_{suffix}"] = float(sub.groupby("video").moment_f1.mean().mean()) if len(sub) else np.nan
    return out


def append_results(run_dir, rows, name):
    path = run_dir / name
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        key = [c for c in ("protocol", "stage", "model") if c in new.columns]
        done = set(map(tuple, new[key].drop_duplicates().to_numpy()))
        old = old[~old[key].apply(tuple, axis=1).isin(done)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def learning_curve(videos, specs, stage, pos_weight, quick, run_dir, fractions=(0.25, 0.5, 0.75, 1.0), reps=3):
    """Train on a growing share of the training videos (whole channels), evaluate on the fixed
    test videos. Tells us what to expect from the next 100-video batches."""
    train, val, test = by_split(videos)
    rows = []
    channels = sorted({v["channel"] for v in train})
    for spec in specs:
        setting = spec.candidates(True)[0]
        for frac in fractions:
            for rep in range(reps if frac < 1 else 1):
                rng = np.random.default_rng(rep)
                rng.shuffle(channels)
                sub, n_target = [], round(frac * len(train))
                for ch in channels:
                    if len(sub) >= n_target:
                        break
                    sub += [v for v in train if v["channel"] == ch]
                sc, t_fit, _ = fit_one(spec, setting, rep, stage, sub, val, pos_weight, quick)
                sc.tune(val)
                ev = sc.evaluate(test)
                tm = train_metrics(sc, sub)
                rows.append(dict(model=spec.name, stage=stage, fraction=frac, n_train_videos=len(sub), rep=rep,
                                 n_train_rows=int(sum((v["label"] >= 0).sum() for v in sub)),
                                 test_moment_f1=ev.moment_f1.mean(), test_pr_auc=ev.pr_auc.mean(),
                                 test_roc_auc=ev.roc_auc.mean(), **tm))
                print(f"  [learning curve] {spec.name} {len(sub)} videos -> PR-AUC {ev.pr_auc.mean():.3f}, "
                      f"moment F1 {ev.moment_f1.mean():.3f}")
    pd.DataFrame(rows).to_csv(run_dir / "learning_curve.csv", index=False)


# ------------------------------------------------------------------ main
def resolve_models(names, reg):
    if not names or names == ["all"]:
        return list(reg.values())
    out = []
    for n in names:
        full = ALIASES.get(n.upper(), n)
        if full not in reg:
            raise SystemExit(f"unknown model '{n}'. Known: {list(reg)} or aliases {list(ALIASES)}")
        out.append(reg[full])
    return out


def resolve_stages(names):
    if not names or names == ["all"]:
        return list(C.FEATURE_STAGES)
    out = []
    for n in names:
        match = [s for s in C.FEATURE_STAGES if s == n or s.split("_")[0] == n]
        if not match:
            raise SystemExit(f"unknown stage '{n}'. Known: {list(C.FEATURE_STAGES)}")
        out.append(match[0])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="benchmark", help="results sub-folder")
    ap.add_argument("--protocol", choices=["fixed", "cv", "both"], default="both")
    ap.add_argument("--stages", nargs="+", default=["all"])
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=C.CV_FOLDS)
    ap.add_argument("--batches", type=int, nargs="+", default=None, help="use only these 100-video batches")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-copies", action="store_true", help="disable the hidden-signal training copies")
    ap.add_argument("--learning-curve", action="store_true")
    args = ap.parse_args(argv)

    from .device import describe_device
    print(describe_device())
    run_dir = C.RESULTS_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1 if args.quick else args.seeds))
    videos = load_videos(batches=args.batches)
    train, val, test = by_split(videos)
    print(f"videos: {len(videos)} (train {len(train)} / val {len(val)} / test {len(test)}), "
          f"pieces {sum(int((v['label'] >= 0).sum()) for v in videos):,}")
    y_all = np.concatenate([v["label"][v["label"] >= 0] for v in train])
    pos_weight = float((y_all == 0).sum() / max(1, (y_all == 1).sum()))
    reg = registry()
    specs, stages = resolve_models(args.models, reg), resolve_stages(args.stages)

    if args.learning_curve:
        lc_specs = [reg[n] for n in ("Logistic regression", "XGBoost", "MLP (PyTorch, GPU)") if n in reg]
        learning_curve(videos, lc_specs, C.FINAL_STAGE, pos_weight, args.quick, run_dir)
        return

    meta = dict(n_videos=len(videos), n_train=len(train), n_val=len(val), n_test=len(test), seeds=seeds,
                pos_weight=pos_weight, quick=args.quick, protocol=args.protocol, folds=args.folds,
                device=describe_device(), stages={s: stage_n_inputs(s) for s in stages},
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(meta, open(run_dir / f"meta_{int(time.time())}.json", "w"), indent=1)

    summary_rows, t_all = [], time.time()
    for stage in stages:
        for spec in specs:
            t0 = time.time()
            print(f"[{stage}] {spec.name} ...", end=" ", flush=True)
            row = dict(protocol="fixed", stage=stage, model=spec.name, family=spec.family, n_inputs=stage_n_inputs(stage))
            fx = run_fixed(spec, stage, videos, seeds, pos_weight, args.quick, run_dir)
            setting = fx["setting"]
            pv = fx["per_video"].assign(protocol="fixed", stage=stage, model=spec.name)
            if args.protocol in ("fixed", "both"):
                row.update(setting=str(setting), **summarise(fx["per_video"], "test"))
                for k_, v_ in summarise(fx["per_video"], "val").items():
                    row[f"val_{k_}"] = v_
                row["test_chat_hidden_moment_f1"] = summarise(fx["per_video"], "test_chat_hidden").get("moment_f1", np.nan)
                for c in ("threshold", "fit_seconds", "train_pr_auc", "train_roc_auc", "pooled_pr_auc", "pooled_roc_auc",
                          "n_params", "best_epoch", "best_iteration"):
                    if c in fx["extra"]:
                        row[c] = fx["extra"][c].mean()
                summary_rows.append(row)
                pv_rows = [pv]
                if fx["histories"]:
                    json.dump(fx["histories"], open(run_dir / f"history__{_slug(stage)}__{_slug(spec.name)}.json", "w"))
                json.dump(fx["preds"], open(run_dir / f"preds__{_slug(stage)}__{_slug(spec.name)}.json", "w"))
            else:
                pv_rows = []
            if args.protocol in ("cv", "both"):
                cv = run_cv(spec, stage, videos, setting, seeds[:1], pos_weight, args.quick, args.folds)
                crow = dict(protocol="cv", stage=stage, model=spec.name, family=spec.family, n_inputs=stage_n_inputs(stage),
                            setting=str(setting), **summarise(cv["per_video"], "cv_test"))
                for c in ("threshold", "fit_seconds", "train_pr_auc", "train_roc_auc"):
                    if c in cv["extra"]:
                        crow[c] = cv["extra"][c].mean()
                summary_rows.append(crow)
                pv_rows.append(cv["per_video"].assign(protocol="cv", stage=stage, model=spec.name))
            if pv_rows:
                pvdf = pd.concat(pv_rows, ignore_index=True)
                path = run_dir / "per_video.csv"
                if path.exists():
                    old = pd.read_csv(path)
                    old = old[~((old.stage == stage) & (old.model == spec.name))]
                    pvdf = pd.concat([old, pvdf], ignore_index=True)
                pvdf.to_csv(path, index=False)
            append_results(run_dir, [r for r in summary_rows if r["stage"] == stage and r["model"] == spec.name], "summary.csv")
            shown = [r for r in summary_rows if r["stage"] == stage and r["model"] == spec.name]
            msg = " | ".join(f"{r['protocol']}: F1 {r.get('moment_f1', np.nan):.3f} PR-AUC {r.get('pr_auc', np.nan):.3f} "
                             f"AUC {r.get('roc_auc', np.nan):.3f}" for r in shown)
            print(f"{msg}  ({time.time() - t0:.0f} s)")
    print(f"\ndone in {(time.time() - t_all) / 60:.1f} min -> {run_dir}/summary.csv  (now run: python -m fable.report --run {args.run})")


if __name__ == "__main__":
    main()
