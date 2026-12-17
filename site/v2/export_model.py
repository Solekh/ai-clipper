"""Turn the 50-video training pickle into files the site can load on any machine.

The pickle (training/results/benchmark/models/S5__temporal__XGBoost.pkl) was saved on the GPU box
with device=cuda, and a CPU-only xgboost refuses to unpickle it ("input stream corrupted").
The trees themselves are fine: we read the saved booster, keep only its Model part and write it as
plain xgboost JSON, plus a small meta.json with what the site needs (stage, threshold, early stop).

    python site/v2/export_model.py
"""
import json
import pickle
import struct
import sys
from pathlib import Path

import xgboost as xgb

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SOURCE = REPO / 'training' / 'results' / 'benchmark' / 'models' / 'S5__temporal__XGBoost.pkl'
OUT = ROOT / 'model'
CV_METRICS = {'pr_auc': 0.190, 'roc_auc': 0.609, 'moment_f1': 0.344, 'spearman': 0.203,
              'random_pr_auc': 0.111, 'random_moment_f1': 0.321}

sys.path.insert(0, str(REPO / 'training'))

NUMBERS = {'i': ('>b', 1), 'U': ('>B', 1), 'I': ('>h', 2), 'l': ('>i', 4), 'L': ('>q', 8),
           'd': ('>f', 4), 'D': ('>d', 8)}


class UBJReader:
    """Minimal reader for the UBJSON that xgboost uses to serialise a booster."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def _char(self):
        c = chr(self.data[self.pos])
        self.pos += 1
        return c

    def _peek(self):
        return chr(self.data[self.pos])

    def _number(self, kind):
        fmt, size = NUMBERS[kind]
        value = struct.unpack(fmt, self.data[self.pos:self.pos + size])[0]
        self.pos += size
        return value

    def _text(self):
        size = self._number(self._char())
        value = self.data[self.pos:self.pos + size].decode('utf-8')
        self.pos += size
        return value

    def value(self, kind=None):
        kind = kind or self._char()
        if kind in NUMBERS:
            return self._number(kind)
        if kind == 'S':
            return self._text()
        if kind in 'TFZ':
            return {'T': True, 'F': False, 'Z': None}[kind]
        if kind == '[':
            return self._array()
        if kind == '{':
            return self._object()
        raise ValueError(f'unknown UBJSON type {kind!r} at byte {self.pos - 1}')

    def _array(self):
        item_kind = count = None
        if self._peek() == '$':
            self.pos += 1
            item_kind = self._char()
        if self._peek() == '#':
            self.pos += 1
            count = self._number(self._char())
        if count is not None:
            return [self.value(item_kind) for _ in range(count)]
        items = []
        while self._peek() != ']':
            items.append(self.value())
        self.pos += 1
        return items

    def _object(self):
        out = {}
        while self._peek() != '}':
            key = self._text()
            out[key] = self.value()
        self.pos += 1
        return out


def read_pickle(path):
    """The training pack (name, stage, threshold, ...) and the raw serialised booster."""
    captured = []
    original = xgb.Booster.__setstate__
    xgb.Booster.__setstate__ = lambda booster, state: captured.append(bytes(state['handle']))
    try:
        pack = pickle.load(open(path, 'rb'))
    finally:
        xgb.Booster.__setstate__ = original
    return pack, captured[0]


def main():
    pack, raw = read_pickle(SOURCE)
    booster_json = UBJReader(raw).value()
    learner = booster_json['Model']['learner']
    best_iteration = int(learner['attributes']['best_iteration'])
    booster = xgb.Booster()
    booster.load_model(bytearray(json.dumps(booster_json['Model']).encode()))
    assert booster.num_features() == len(pack['feature_names'])
    OUT.mkdir(exist_ok=True)
    booster.save_model(str(OUT / 'model.json'))
    meta = {'name': pack['name'], 'stage': pack['stage'], 'threshold': pack['threshold'],
            'best_iteration': best_iteration, 'videos': 50, 'features': pack['feature_names'],
            'cv_metrics': CV_METRICS, 'source': SOURCE.relative_to(REPO).as_posix()}
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"{pack['name']} {pack['stage']}: {booster.num_boosted_rounds()} trees, early stop at "
          f"{best_iteration}, {booster.num_features()} inputs, threshold {pack['threshold']:.3f} -> {OUT}")


if __name__ == '__main__':
    main()
