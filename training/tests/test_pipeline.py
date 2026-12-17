"""Unit tests on synthetic data (no real videos needed):  python -m pytest tests -q"""
import os
import sys
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def env():
    tmp = Path(tempfile.mkdtemp(prefix="fable_test_"))
    from make_synthetic import make
    make(tmp / "src", n_videos=24)
    os.environ["FABLE_DATA"] = str(tmp / "src")
    os.environ["FABLE_RESULTS"] = str(tmp / "results")
    os.environ["FABLE_DEVICE"] = os.environ.get("FABLE_DEVICE", "cpu")
    import fable.config as C
    importlib.reload(C)
    C.DATA_DIR = tmp / "data"; C.DATA_DIR.mkdir()
    C.DATASET_FILE, C.VIDEO_TABLE, C.SPLIT_FILE = C.DATA_DIR / "dataset.csv", C.DATA_DIR / "videos.csv", C.DATA_DIR / "split.csv"
    for m in ("fable.data", "fable.features", "fable.splits", "fable.metrics", "fable.models", "fable.train", "fable.report", "fable.prepare"):
        if m in sys.modules:
            importlib.reload(sys.modules[m])
    from fable.prepare import main as prepare
    prepare([])
    return tmp


def test_dataset_and_split(env):
    from fable import config as C
    ds = pd.read_csv(C.DATASET_FILE)
    assert ds.video_id.nunique() == 24 and set(ds.label.unique()) == {-1, 0, 1}
    share = ds[ds.label >= 0].groupby("video_id").label.mean()
    assert (abs(share - 0.10) < 0.02).all()
    split = pd.read_csv(C.SPLIT_FILE)
    assert split.groupby("channel").split.nunique().max() == 1          # no channel leakage
    assert set(split.split) == {"train", "val", "test"}
    assert (split.batch == 1).all()


def test_split_is_append_only(env):
    from fable.splits import make_split
    vids = pd.DataFrame({"video_id": [f"v{i}" for i in range(20)], "channel": [f"c{i % 7}" for i in range(20)],
                         "has_chat": [i % 3 == 0 for i in range(20)]})
    first = make_split(vids.iloc[:12], None, seed=1, batch_size=10)
    more = make_split(vids, first, seed=99, batch_size=10)
    merged = first.merge(more, on="video_id", suffixes=("_a", "_b"))
    assert (merged.split_a == merged.split_b).all()                      # old assignments untouched
    assert more.groupby("channel").split.nunique().max() == 1
    assert sorted(more.batch.unique()) == [1, 2]


def test_feature_stages_shapes(env):
    from fable import config as C
    from fable.data import load_videos
    from fable.features import stage_matrix, stage_n_inputs, feature_names, training_rows
    vids = load_videos()
    v = vids[0]
    for s in C.FEATURE_STAGES:
        X = stage_matrix(v, s)
        assert X.shape == (len(v["label"]), stage_n_inputs(s)) == (len(v["label"]), len(feature_names(s)))
        assert np.isfinite(X).all()
    X, y, g = training_rows(vids[:4], "S3_+visual (set B)")
    assert len(X) == len(y) == len(g) and set(np.unique(y)) <= {0.0, 1.0}
    # hidden chat must look like a no-chat video
    chat_v = next(v for v in vids if v["has_chat"])
    Z = stage_matrix(chat_v, "S2_+chat (set A)", hide=("chat",))
    assert np.allclose(Z[:, 8:11], 0)


def test_metrics_sanity(env):
    from fable.metrics import evaluate_video, tune_threshold, bootstrap_ci
    rng = np.random.default_rng(0)
    label = np.zeros(200, int); label[[20, 21, 22, 90, 91, 150, 151]] = 1; label[:4] = -1
    heat = rng.random(200); heat[label == 1] += 1
    perfect = heat.copy()
    m = evaluate_video(perfect / perfect.max(), heat, label, tune_threshold([perfect / perfect.max()], [label]))
    assert m["roc_auc"] == 1.0 and m["pr_auc"] > 0.999 and m["moment_recall"] == 1.0
    rand = evaluate_video(rng.random(200), heat, label, 0.9)
    assert rand["roc_auc"] < 0.8
    mean, lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8])
    assert lo <= mean <= hi


def test_grouped_folds_cover_every_video(env):
    from fable.data import load_videos
    from fable.splits import grouped_folds
    vids = load_videos()
    seen = []
    for tr, va, te in grouped_folds(vids, 4):
        ids = lambda s: {v["id"] for v in s}
        assert not (ids(tr) & ids(te)) and not (ids(va) & ids(te)) and not (ids(tr) & ids(va))
        assert not ({v["channel"] for v in tr} & {v["channel"] for v in te})
        seen += list(ids(te))
    assert sorted(seen) == sorted(v["id"] for v in vids)


def test_nn_trains_and_pickles(env):
    import pickle
    from fable.nn import TabularMLP, SequenceNet
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 12)).astype(np.float32)
    y = ((X[:, 0] + X[:, 1]) > 1.2).astype(np.float32)
    net = TabularMLP(12, width=32, depth=2, epochs=15, patience=5, pos_weight=5, seed=0).fit(X, y, X[:300], y[:300])
    p = net.predict_proba(X)[:, 1]
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, p) > 0.85
    net2 = pickle.loads(pickle.dumps(net))
    assert np.allclose(net2.predict_proba(X[:50])[:, 1], p[:50], atol=1e-4)
    seqs = [(rng.normal(size=(80, 6)).astype(np.float32), rng.integers(0, 2, 80)) for _ in range(6)]
    for x, yy in seqs:
        yy[:] = (x[:, 0] > 0.5)
    s = SequenceNet(6, hidden=16, epochs=8, patience=4, crop=40, seed=0).fit(seqs, seqs[:2])
    assert s.predict_video(seqs[0][0]).shape == (80,)


def test_end_to_end_quick(env):
    from fable import config as C
    from fable.train import main as train
    from fable.report import build
    train(["--run", "t", "--quick", "--stages", "S0", "S2", "--models", "LR", "XGB", "MLP", "RANDOM", "--protocol", "both", "--folds", "3"])
    train(["--run", "t", "--quick", "--stages", "S2", "--models", "GRU", "SVM", "--protocol", "fixed"])
    run = C.RESULTS_DIR / "t"
    summ = pd.read_csv(run / "summary.csv")
    assert {"fixed", "cv"} <= set(summ.protocol)
    assert summ[(summ.model == "Logistic regression") & (summ.protocol == "cv")].pr_auc.iloc[0] > 0.12   # beats chance on synthetic signal
    assert (run / "models").exists() and any((run / "models").glob("*.pkl"))
    build("t")
    assert (run / "REPORT.md").exists() and len(list((run / "plots").glob("*.png"))) >= 4
