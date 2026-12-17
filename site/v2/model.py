"""The 50-video XGBoost model for the v2 site.

Inputs are built by the training code itself (fable.features.stage_matrix), so a new video is
described exactly like the 50 training videos. Like sklearn's predict_proba after early stopping,
only the trees up to the best iteration are used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO / 'training'))

from fable.features import feature_names, stage_matrix  # noqa: E402


class ReplayModel:
    def __init__(self, folder=ROOT / 'model'):
        self.meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        self.booster = xgb.Booster(model_file=str(folder / 'model.json'))
        if feature_names(self.stage) != self.meta['features']:
            raise RuntimeError('the model and fable/features.py describe different inputs')

    @property
    def stage(self):
        return self.meta['stage']

    @property
    def threshold(self):
        return self.meta['threshold']

    def score(self, raw):
        """Highlight probability for every 10-second piece of one video (raw feature table)."""
        X = stage_matrix({'raw': raw}, self.stage)
        rounds = (0, self.meta['best_iteration'] + 1)
        return np.asarray(self.booster.predict(xgb.DMatrix(X), iteration_range=rounds), float)
