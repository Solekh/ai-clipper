"""Model zoo. Every model is wrapped so train.py can treat them identically:

    spec.kind      "baseline" | "row" | "seq"
    spec.settings  candidate hyper-parameter settings (chosen on the VALIDATION videos)
    spec.build(setting, seed, n_in, pos_weight, quick) -> model with
        row  : fit(X, y, Xv, yv) ; predict_proba(X)[:, 1]
        seq  : fit(train_seqs, val_seqs) ; predict_video(X)

Classical models run on CPU (scikit-learn); XGBoost uses the GPU when one is present; the
neural models run on whatever fable.device.pick_device() finds.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .device import xgb_device

try:
    from xgboost import XGBClassifier
except ImportError:                                   # pragma: no cover
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:                                   # pragma: no cover
    LGBMClassifier = None


# ------------------------------------------------------------------ wrappers
class SkModel:
    """sklearn estimator with the uniform fit(X, y, Xv, yv) signature."""
    def __init__(self, est):
        self.est = est

    def fit(self, X, y, Xv=None, yv=None):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)

    def importances(self):
        last = self.est[-1] if hasattr(self.est, "steps") else self.est
        if hasattr(last, "feature_importances_"):
            return np.asarray(last.feature_importances_)
        if hasattr(last, "coef_"):
            return np.abs(np.asarray(last.coef_).ravel())
        return None


class PlattSVM(SkModel):
    """SVM scored with decision_function, mapped to [0, 1] by a Platt (logistic) fit.
    RBF-SVMs are O(n^2): trained on at most `max_rows` stratified rows."""
    def __init__(self, est, max_rows=None, seed=0):
        super().__init__(est)
        self.max_rows, self.seed = max_rows, seed

    def fit(self, X, y, Xv=None, yv=None):
        if self.max_rows and len(y) > self.max_rows:
            rng = np.random.default_rng(self.seed)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            k_pos = min(len(pos), self.max_rows // 4)
            idx = np.concatenate([rng.choice(pos, k_pos, replace=False),
                                  rng.choice(neg, self.max_rows - k_pos, replace=False)])
            X, y = X[idx], y[idx]
        self.est.fit(X, y)
        d = self.est.decision_function(X)
        self.platt = LogisticRegression(C=1.0).fit(d[:, None], y)
        return self

    def predict_proba(self, X):
        return self.platt.predict_proba(self.est.decision_function(X)[:, None])


class XGBModel(SkModel):
    def fit(self, X, y, Xv=None, yv=None):
        if Xv is not None:
            self.est.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        else:
            self.est.set_params(early_stopping_rounds=None).fit(X, y)
        return self


class LGBModel(SkModel):
    def fit(self, X, y, Xv=None, yv=None):
        import lightgbm as lgb
        if Xv is not None:
            self.est.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            self.est.fit(X, y)
        return self


# ------------------------------------------------------------------ registry
@dataclass
class Spec:
    name: str
    kind: str                      # baseline | row | seq
    family: str                    # baseline | linear | kernel | neighbours | trees | boosting | neural
    settings: list
    build: Callable = None
    quick_settings: list = field(default_factory=list)
    needs_gpu: bool = False

    def candidates(self, quick):
        return (self.quick_settings or self.settings[:1]) if quick else self.settings


def _lr(C, s, n_in, pw, quick):
    return SkModel(make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)))


def _linsvm(C, s, n_in, pw, quick):
    return PlattSVM(make_pipeline(StandardScaler(), LinearSVC(C=C, class_weight="balanced", max_iter=20000, dual=False)), seed=s)


def _rbfsvm(C, s, n_in, pw, quick):
    return PlattSVM(make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced",
                                                        cache_size=1500, random_state=s)),
                    max_rows=4000 if quick else 8000, seed=s)


def _knn(k, s, n_in, pw, quick):
    return SkModel(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)))


def _rf(leaf, s, n_in, pw, quick):
    return SkModel(RandomForestClassifier(n_estimators=100 if quick else 400, min_samples_leaf=leaf, max_features="sqrt",
                                          class_weight="balanced_subsample", n_jobs=-1, random_state=s))


def _et(leaf, s, n_in, pw, quick):
    return SkModel(ExtraTreesClassifier(n_estimators=100 if quick else 400, min_samples_leaf=leaf, max_features="sqrt",
                                        class_weight="balanced_subsample", n_jobs=-1, random_state=s))


def _xgb(depth, s, n_in, pw, quick):
    return XGBModel(XGBClassifier(n_estimators=200 if quick else 1500, learning_rate=0.03, max_depth=depth,
                                  min_child_weight=5, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
                                  scale_pos_weight=pw, eval_metric="aucpr", early_stopping_rounds=80,
                                  tree_method="hist", device=xgb_device(), random_state=s, n_jobs=-1))


def _lgb(leaves, s, n_in, pw, quick):
    return LGBModel(LGBMClassifier(n_estimators=200 if quick else 1500, learning_rate=0.03, num_leaves=leaves,
                                   min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                   reg_lambda=2.0, scale_pos_weight=pw, random_state=s, verbose=-1, n_jobs=-1))


def _mlp(cfg, s, n_in, pw, quick):
    from .nn import TabularMLP
    width, depth = cfg
    return TabularMLP(n_in, width=width, depth=depth, pos_weight=pw, seed=s,
                      epochs=30 if quick else 120, patience=6 if quick else 15)


def _seq(hidden, s, n_in, pw, quick):
    from .nn import SequenceNet
    return SequenceNet(n_in, hidden=hidden, pos_weight=pw, seed=s, epochs=40 if quick else 160,
                       patience=8 if quick else 20)


def registry():
    specs = [
        Spec("Random scores", "baseline", "baseline", ["-"]),
        Spec("Loudest pieces (rule)", "baseline", "baseline", ["-"]),
        Spec("Logistic regression", "row", "linear", [0.03, 0.1, 0.3, 1.0], _lr, [0.1]),
        Spec("Linear SVM", "row", "linear", [0.003, 0.01, 0.1], _linsvm, [0.01]),
        Spec("RBF SVM", "row", "kernel", [0.5, 2.0], _rbfsvm, [1.0]),
        Spec("k-NN", "row", "neighbours", [50, 150], _knn, [100]),
        Spec("Random forest", "row", "trees", [5, 20], _rf, [10]),
        Spec("Extra trees", "row", "trees", [5, 20], _et, [10]),
    ]
    if XGBClassifier is not None:
        specs.append(Spec("XGBoost", "row", "boosting", [2, 3, 5], _xgb, [3]))
    if LGBMClassifier is not None:
        specs.append(Spec("LightGBM", "row", "boosting", [7, 15, 31], _lgb, [15]))
    specs += [
        Spec("MLP (PyTorch, GPU)", "row", "neural", [(128, 2), (256, 3), (512, 4)], _mlp, [(128, 2)], needs_gpu=True),
        Spec("BiGRU sequence net (PyTorch, GPU)", "seq", "neural", [64, 128], _seq, [64], needs_gpu=True),
    ]
    return {s.name: s for s in specs}
