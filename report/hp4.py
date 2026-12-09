import json, sys, time
sys.path.insert(0, '/home/ssm-user/hp/extlib')
s5 = open('research/exp5.py').read().split('vid=D.video_id')[0]
s5 = s5.replace('/workspace/eval380/AI_FABLE/data/dataset.csv', 'data/dataset.csv').replace("device='cuda'", "device='cpu',n_jobs=2")
s10 = open('research/exp10.py').read().split('\n', 1)[1].split('RES={}')[0]
s10 = s10.replace("OUT='/workspace/research/task1'; os.makedirs(OUT,exist_ok=True)", '')
exec(s5); exec(s10)
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

X = D[F].fillna(0).values


def run_m(make):
    pr = np.zeros(len(D))
    for a, b in FOLDS:
        pr[b] = make().fit(X[a], hr[a]).predict(X[b])
    return pr


MLP0 = dict(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, batch_size=200, activation='relu')
ET0 = dict(n_estimators=200, min_samples_leaf=20, max_features=0.5, max_depth=None)
LGB0 = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, max_depth=6, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=0.0)
G = [
    # MLP: more values of each parameter
    ('MLP', 'hidden=(64,)', dict(hidden_layer_sizes=(64,))),
    ('MLP', 'hidden=(128,)', dict(hidden_layer_sizes=(128,))),
    ('MLP', 'hidden=(256,128)', dict(hidden_layer_sizes=(256, 128))),
    ('MLP', 'hidden=(512,256)', dict(hidden_layer_sizes=(512, 256))),
    ('MLP', 'alpha=1e-2', dict(alpha=1e-2)),
    ('MLP', 'alpha=0.03', dict(alpha=0.03)),
    ('MLP', 'alpha=0.3', dict(alpha=0.3)),
    ('MLP', 'lr=3e-4', dict(learning_rate_init=3e-4)),
    ('MLP', 'lr=3e-3', dict(learning_rate_init=3e-3)),
    ('MLP', 'activation=tanh', dict(activation='tanh')),
    ('MLP', 'batch=64', dict(batch_size=64)),
    ('MLP', 'batch=1000', dict(batch_size=1000)),
    # MLP: combinations of the best single changes
    ('MLP', 'alpha=0.1 + hidden=(32,)', dict(alpha=0.1, hidden_layer_sizes=(32,))),
    ('MLP', 'alpha=0.1 + hidden=(256,128,64)', dict(alpha=0.1, hidden_layer_sizes=(256, 128, 64))),
    ('MLP', 'alpha=0.1 + lr=1e-2', dict(alpha=0.1, learning_rate_init=1e-2)),
    ('MLP', 'alpha=0.1 + tanh', dict(alpha=0.1, activation='tanh')),
    ('MLP', 'alpha=0.1 + hidden=(32,) + lr=1e-2', dict(alpha=0.1, hidden_layer_sizes=(32,), learning_rate_init=1e-2)),
    # ExtraTrees: more values + combinations
    ('ET', 'n_estimators=100', dict(n_estimators=100)),
    ('ET', 'n_estimators=400', dict(n_estimators=400)),
    ('ET', 'min_samples_leaf=10', dict(min_samples_leaf=10)),
    ('ET', 'min_samples_leaf=50', dict(min_samples_leaf=50)),
    ('ET', 'max_features=0.3', dict(max_features=0.3)),
    ('ET', 'max_features=0.7', dict(max_features=0.7)),
    ('ET', 'max_depth=10', dict(max_depth=10)),
    ('ET', 'max_depth=20', dict(max_depth=20)),
    ('ET', 'leaf=50 + max_features=0.3', dict(min_samples_leaf=50, max_features=0.3)),
    ('ET', 'leaf=50 + n_estimators=400', dict(min_samples_leaf=50, n_estimators=400)),
    # LightGBM (new model): one parameter at a time + one combination
    ('LGB', 'base', {}),
    ('LGB', 'learning_rate=0.02', dict(learning_rate=0.02)),
    ('LGB', 'learning_rate=0.1', dict(learning_rate=0.1)),
    ('LGB', 'num_leaves=15', dict(num_leaves=15)),
    ('LGB', 'num_leaves=255 + depth=-1', dict(num_leaves=255, max_depth=-1)),
    ('LGB', 'max_depth=3', dict(max_depth=3)),
    ('LGB', 'min_child_samples=100', dict(min_child_samples=100)),
    ('LGB', 'n_estimators=800 + lr=0.02', dict(n_estimators=800, learning_rate=0.02)),
    ('LGB', 'reg_lambda=10', dict(reg_lambda=10.0)),
    ('LGB', 'colsample=0.5', dict(colsample_bytree=0.5)),
]
OUTR = {}
for m, name, ch in G:
    t = time.time()
    if m == 'MLP':
        P2 = dict(MLP0, **ch)
        mk = lambda: make_pipeline(StandardScaler(), MLPRegressor(early_stopping=True, max_iter=60, random_state=0, **P2))
    elif m == 'ET':
        P2 = dict(ET0, **ch)
        mk = lambda: ExtraTreesRegressor(n_jobs=2, random_state=0, **P2)
    else:
        P2 = dict(LGB0, **ch)
        mk = lambda: lgb.LGBMRegressor(n_jobs=2, verbose=-1, random_state=0, **P2)
    try:
        r = ev(run_m(mk))
    except Exception as e:
        r = {'error': str(e)[:200]}
    r['sec'] = round(time.time() - t)
    r['params'] = {k: str(v) for k, v in P2.items()}
    OUTR[m + ' ' + name] = r
    print(m, name, {k: r.get(k) for k in ('spearman', 'mAP15', 'top10_F1', 'sec')}, flush=True)
    json.dump(OUTR, open('hp4_results.json', 'w'), indent=1)
print('DONE', flush=True)
