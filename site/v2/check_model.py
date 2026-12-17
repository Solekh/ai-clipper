"""Sanity check: score the 50 training videos (training/sample_data) through the v2 code path.

These videos were used for training, so the numbers are in-sample and must be ABOVE the
cross-validation numbers in meta.json. If the site built its inputs differently from training,
the model would score like random (PR-AUC ~0.11) - that is what this check catches.

    python site/v2/check_model.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model import REPO, ReplayModel

sys.path.insert(0, str(REPO / 'training'))
from fable.metrics import evaluate_video  # noqa: E402

DATA = REPO / 'training' / 'sample_data'
METRICS = ['pr_auc', 'roc_auc', 'moment_f1', 'spearman']


def main():
    model = ReplayModel()
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted((DATA / 'features').glob('*.csv')):
        raw = pd.read_csv(path)
        labels = pd.read_csv(DATA / 'labels' / path.name)
        n = min(len(raw), len(labels))
        raw, labels = raw.iloc[:n].reset_index(drop=True), labels.iloc[:n]
        heat, label = labels.heat.to_numpy(float), labels.label.to_numpy(int)
        model_row = evaluate_video(model.score(raw), heat, label, model.threshold)
        random_row = evaluate_video(rng.random(n), heat, label, model.threshold)
        rows.append({**{m: model_row[m] for m in METRICS}, **{'random_' + m: random_row[m] for m in METRICS}})
    table = pd.DataFrame(rows).mean()
    cv = model.meta['cv_metrics']
    print(f'{len(rows)} videos, {model.meta["name"]} {model.stage}, threshold {model.threshold:.3f}')
    print(f'{"metric":<10} {"in-sample":>10} {"random":>8} {"CV (report)":>12}')
    for m in METRICS:
        print(f'{m:<10} {table[m]:>10.3f} {table["random_" + m]:>8.3f} {cv.get(m, float("nan")):>12.3f}')
    if table['pr_auc'] < cv['pr_auc']:
        sys.exit('in-sample PR-AUC is below the CV result: the site inputs do not match training')


if __name__ == '__main__':
    main()
