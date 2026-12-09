"""Feature construction identical to research/exp5.py (raw + per-video z-score + +-1/+-2 neighbours + position)."""
import pandas as pd

BASE = ['loud', 'loud_jump', 'pitch', 'silence', 'sharp', 'words_ps', 'laughs', 'excl', 'chat', 'chat_laughs',
        'has_chat', 'smile', 'mouth_open', 'surprise', 'face_visible', 'head_move', 'motion', 'scene_cuts']
POS = ['pos', 'dur_min']


def build_features(D, keep_mask=None):
    D = D.copy()
    g = D.groupby('video_id')
    D['n'] = g.piece.transform('count')
    D['pos'] = g.cumcount() / D.n
    D['dur_min'] = D.n * 10 / 60
    if keep_mask is not None:
        D = D[keep_mask.values].copy().reset_index(drop=True)
    g = D.groupby('video_id')
    Z = []
    for c in BASE:
        m = g[c].transform('mean')
        s = g[c].transform('std').replace(0, 1).fillna(1)
        D[c + '_z'] = (D[c] - m) / s
        Z.append(c + '_z')
    ctx = {}
    for c in Z:
        for k in (-2, -1, 1, 2):
            ctx[c + '_s' + str(k)] = D.groupby('video_id')[c].shift(k).fillna(0)
    D = pd.concat([D, pd.DataFrame(ctx)], axis=1)
    return D, BASE + Z + list(ctx) + POS
