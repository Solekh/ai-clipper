import json, sys, time
sys.path.insert(0, '/home/ssm-user/hp/extlib')
s5 = open('research/exp5.py').read().split('vid=D.video_id')[0]
s5 = s5.replace('/workspace/eval380/AI_FABLE/data/dataset.csv', 'data/dataset.csv').replace("device='cuda'", "device='cpu',n_jobs=2")
s10 = open('research/exp10.py').read().split('\n', 1)[1].split('RES={}')[0]
s10 = s10.replace("OUT='/workspace/research/task1'; os.makedirs(OUT,exist_ok=True)", '')
exec(s5); exec(s10)
import pandas as pd
from sklearn.linear_model import LogisticRegression, Lasso, ElasticNet
from sklearn.svm import LinearSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostRegressor

X = D[F].fillna(0).values
# LogReg is a classifier: target = piece is in the top 15% of its own video's replay curve
yb = (pd.Series(hr) >= pd.Series(hr).groupby(np.asarray(vid)).transform(lambda s: s.quantile(0.85))).astype(int).values


def run_m(make, y=None, proba=False):
    y = hr if y is None else y
    pr = np.zeros(len(D))
    for a, b in FOLDS:
        m = make().fit(X[a], y[a])
        pr[b] = m.predict_proba(X[b])[:, 1] if proba else m.predict(X[b])
    return pr


sc = lambda m: (lambda: make_pipeline(StandardScaler(), m()))
M = [
    ('Logistic Regression (top-15% class)', lambda: run_m(sc(lambda: LogisticRegression(C=1.0, max_iter=2000)), y=yb, proba=True)),
    ('Lasso (alpha=1e-3)', lambda: run_m(sc(lambda: Lasso(alpha=1e-3, max_iter=5000)))),
    ('ElasticNet (alpha=1e-3, l1=0.5)', lambda: run_m(sc(lambda: ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=5000)))),
    ('Linear SVR (C=0.1)', lambda: run_m(sc(lambda: LinearSVR(C=0.1, max_iter=5000, random_state=0)))),
    ('kNN (k=50)', lambda: run_m(sc(lambda: KNeighborsRegressor(n_neighbors=50, weights='distance', n_jobs=2)))),
    ('HistGradientBoosting 300', lambda: run_m(lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=0))),
    ('LightGBM 300', lambda: run_m(lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, max_depth=6, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, verbose=-1, random_state=0))),
    ('CatBoost 300', lambda: run_m(lambda: CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, thread_count=2, verbose=0, random_seed=0))),
]
OUTR = {}
for name, f in M:
    t = time.time()
    try:
        r = ev(f())
    except Exception as e:
        r = {'error': str(e)[:200]}
    r['sec'] = round(time.time() - t)
    OUTR[name] = r
    print(name, r, flush=True)
    json.dump(OUTR, open('models4_results.json', 'w'), indent=1)
print('DONE', flush=True)
