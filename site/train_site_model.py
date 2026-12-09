import json, warnings
import pandas as pd, numpy as np, xgboost as xgb
from mr_features import BASE, build_features
warnings.filterwarnings('ignore')

D = pd.read_csv('/workspace/eval380/AI_FABLE/data/dataset.csv').sort_values(['video_id', 'piece']).reset_index(drop=True)
D, F = build_features(D, keep_mask=D.label >= 0)
D['hrank'] = D.groupby('video_id').heat.rank(pct=True)
m = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, tree_method='hist', device='cuda', random_state=0)
m.fit(D[F].values, D.hrank.values)
m.save_model('/workspace/site/model.json')
json.dump({'features': F, 'videos': int(D.video_id.nunique()), 'rows': int(len(D))}, open('/workspace/site/model_meta.json', 'w'))
print('trained on', D.video_id.nunique(), 'videos,', len(D), 'pieces,', len(F), 'features')
