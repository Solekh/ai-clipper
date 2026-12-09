"""Learning curve on Mr. HiSum pieces: how much do 50 -> 165 -> 500 -> 1000 -> 2000 videos help?

  python hisum_train.py --data data_hisum --out results_hisum

Fixed test (default 200) and validation (100) videos; training subsets drawn from the rest.
Metrics per test video (as AI Clipper): PR-AUC of label 1 vs 0, moment F1 with the threshold
tuned on validation videos (metrics.py from AI Clipper), then mean and 95 % bootstrap CI.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from metrics import evaluate_video, tune_threshold

CONTEXT = 2


def load(data, ids):
    out = {}
    for v in ids:
        z = np.load(Path(data) / "pieces" / f"{v}.npz")
        out[v] = (z["X"].astype(np.float32), z["heat"], z["label"].astype(int))
    return out


class Featurizer:
    """Standardise -> PCA (fit on train pieces) -> add +-2 piece context mean, delta and position."""

    def __init__(self, dim=128, seed=0):
        self.sc, self.pca = StandardScaler(), PCA(dim, random_state=seed)

    def fit(self, videos):
        X = np.concatenate([x for x, _, _ in videos])
        self.pca.fit(self.sc.fit_transform(X))
        return self

    def transform_one(self, X):
        z = self.pca.transform(self.sc.transform(X))
        n = len(z)
        pad = np.pad(z, ((CONTEXT, CONTEXT), (0, 0)), mode="edge")
        ctx = np.mean([pad[i:i + n] for i in range(2 * CONTEXT + 1)], axis=0)
        pos = np.arange(n) / max(n - 1, 1)
        return np.hstack([z, ctx, z - ctx, np.c_[pos, pos ** 2, np.full(n, n / 36.0)]]).astype(np.float32)


def stack(videos, fz):
    X, y = [], []
    for x, _, lab in videos:
        f, k = fz.transform_one(x), lab >= 0
        X.append(f[k]), y.append(lab[k])
    return np.concatenate(X), np.concatenate(y)


# ------------------------------------------------------------------ models
def fit_lr(X, y, Xv, yv, seed):
    m = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    m.fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_xgb(X, y, Xv, yv, seed):
    import xgboost as xgb
    dev = "cuda"
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        dev = "cpu"
    m = xgb.XGBClassifier(n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.5, min_child_weight=5, reg_lambda=2.0,
                          scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                          tree_method="hist", device=dev, eval_metric="aucpr",
                          early_stopping_rounds=50, random_state=seed)
    m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    return lambda Z: m.predict_proba(Z)[:, 1]


def fit_mlp(X, y, Xv, yv, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.3),
                        nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    pw = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, yt = torch.tensor(X, device=dev), torch.tensor(y, dtype=torch.float32, device=dev)
    Xvt = torch.tensor(Xv, device=dev)
    best, best_state, bad = -1, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(200):
        net.train()
        for idx in torch.randperm(len(Xt), generator=g).split(512):
            idx = idx.to(dev)
            opt.zero_grad()
            loss_fn(net(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ap = average_precision_score(yv, net(Xvt).squeeze(1).cpu().numpy())
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(Z):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(Z, device=dev)).squeeze(1)).cpu().numpy()
    return predict


MODELS = {"Logistic regression": fit_lr, "XGBoost": fit_xgb, "MLP (PyTorch, GPU)": fit_mlp}


def per_video(score_fn, videos, fz, threshold):
    rows = []
    for x, heat, lab in videos:
        s = score_fn(fz.transform_one(x)) if score_fn else np.random.default_rng(len(lab)).random(len(lab))
        k = lab >= 0
        r = evaluate_video(s, heat, lab, threshold)
        r["pr_auc"] = average_precision_score(lab[k] == 1, s[k])
        rows.append(r)
    return pd.DataFrame(rows)


def ci(a, n=2000, seed=0):
    a = np.asarray(a)
    idx = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    m = a[idx].mean(1)
    return a.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_hisum")
    ap.add_argument("--out", default="results_hisum")
    ap.add_argument("--sizes", default="50,165,500,1000,all")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    vids = pd.read_csv(Path(args.data) / "videos.csv").video_id.tolist()
    rng = np.random.default_rng(0)
    rng.shuffle(vids)
    test_ids, val_ids, pool = vids[:args.n_test], vids[args.n_test:args.n_test + args.n_val], vids[args.n_test + args.n_val:]
    pd.DataFrame({"video_id": test_ids + val_ids + pool,
                  "split": ["test"] * len(test_ids) + ["val"] * len(val_ids) + ["train"] * len(pool)}).to_csv(out / "split.csv", index=False)
    data = load(args.data, vids)
    test, val = [data[v] for v in test_ids], [data[v] for v in val_ids]
    sizes = [len(pool) if s == "all" else min(int(s), len(pool)) for s in args.sizes.split(",")]
    sizes = sorted(set(sizes))
    print(f"videos: train pool {len(pool)}, val {len(val)}, test {len(test)}; sizes {sizes}", flush=True)

    records = []
    fz0 = Featurizer().fit([data[v] for v in pool[:min(len(pool), 500)]])
    base = per_video(None, test, fz0, 0.5)
    records.append(dict(model="Random scores", n_train=0, seed=0, **{k: base[k].mean() for k in ("pr_auc", "f1", "precision", "recall", "rho", "top3_recall")}))
    per_video_all = []
    for n in sizes:
        for seed in range(args.seeds if n < len(pool) else 1):
            ids = list(np.random.default_rng(100 + seed).choice(pool, n, replace=False)) if n < len(pool) else pool
            train = [data[v] for v in ids]
            fz = Featurizer(seed=seed).fit(train)
            X, y = stack(train, fz)
            Xv, yv = stack(val, fz)
            for name, fit in MODELS.items():
                t0 = time.time()
                fn = fit(X, y, Xv, yv, seed)
                thr = tune_threshold([fn(fz.transform_one(x)) for x, _, _ in val], [l for _, _, l in val])
                res = per_video(fn, test, fz, thr)
                res["model"], res["n_train"], res["seed"] = name, n, seed
                res["video_id"] = test_ids
                per_video_all.append(res)
                rec = dict(model=name, n_train=n, seed=seed, fit_s=round(time.time() - t0, 1),
                           **{k: res[k].mean() for k in ("pr_auc", "f1", "precision", "recall", "rho", "top3_recall")})
                records.append(rec)
                print(f"[{n} videos, seed {seed}] {name}: PR-AUC {rec['pr_auc']:.3f}, moment F1 {rec['f1']:.3f} ({rec['fit_s']}s)", flush=True)
            pd.DataFrame(records).to_csv(out / "learning_curve.csv", index=False)
    pv = pd.concat(per_video_all)
    pv.to_csv(out / "per_video.csv", index=False)
    write_report(out, pd.DataFrame(records), pv, len(pool), len(val), len(test), base)


def write_report(out, rec, pv, n_pool, n_val, n_test, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve = rec[rec.n_train > 0].groupby(["model", "n_train"])[["pr_auc", "f1"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in ((axes[0], "pr_auc", "PR-AUC (test videos)"), (axes[1], "f1", "Moment F1 (test videos)")):
        for m, g in curve.groupby("model"):
            ax.plot(g.n_train, g[metric], marker="o", label=m)
        ax.axhline(base[metric].mean(), ls="--", c="grey", label="random")
        ax.set_xscale("log"), ax.set_xlabel("training videos"), ax.set_title(title), ax.grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "plots" / "learning_curve.png", dpi=120)

    lines = ["# AI Clipper on Mr. HiSum — learning curve", "",
             f"Data: Mr. HiSum (NeurIPS 2023, CC BY 4.0) labels + YouTube-8M frame features (rgb 1024 + audio 128, 1 fps). "
             f"Pieces of 10 s, label = top 10 % by Most Replayed per video, first/last 2 % ignored (same rule as AI Clipper).",
             f"Train pool {n_pool} videos, validation {n_val}, fixed test {n_test}. Features: PCA-128 of piece mean/std + ±2 piece context + position.",
             "Note: YouTube-8M features cover only the first ~5-6 minutes of each video, and there is no chat/face/transcript signal — "
             "numbers are NOT directly comparable with the 50/165-video AI Clipper runs, only the trend with more videos is.", "",
             "## Learning curve (mean over seeds; CI over test videos for the largest size)", "",
             "| Model | " + " | ".join(f"{n} videos" for n in sorted(curve.n_train.unique())) + " |",
             "|---|" + "---|" * curve.n_train.nunique()]
    for m, g in curve.groupby("model"):
        cells = [f"PR-AUC {r.pr_auc:.3f} / F1 {r.f1:.3f}" for r in g.sort_values("n_train").itertuples()]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append(f"| Random scores | PR-AUC {base.pr_auc.mean():.3f} / F1 {base.f1.mean():.3f} |")
    nmax = pv.n_train.max()
    lines += ["", f"## Largest training set ({nmax} videos), 95 % bootstrap CI over {n_test} test videos", "",
              "| Model | PR-AUC | Moment F1 | Spearman ρ | top-3 recall |", "|---|---|---|---|---|"]
    for m, g in pv[pv.n_train == nmax].groupby("model"):
        a, f = ci(g.pr_auc), ci(g.f1)
        lines.append(f"| {m} | {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] | {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}] | {g.rho.mean():.3f} | {g.top3_recall.mean():.3f} |")
    lines += ["", "![learning curve](plots/learning_curve.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("report ->", out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
