import json, os, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, '/home/ubuntu/clipper-site/site')
import clipper

for st in sorted(Path('/home/ubuntu/clipper-site/site/jobs').glob('*/status.json')):
    d = st.parent
    s = json.load(open(st))
    if s.get('state') != 'done' or not (d / 'scores.csv').exists():
        continue
    score = pd.read_csv(d / 'scores.csv').score.to_numpy(float)
    picked, _ = clipper.pick_peaks(score, None)
    old = len(s.get('peaks') or [])
    s['peaks'] = [{'start': p * 10, 'end': p * 10 + 10} for p, _ in sorted(picked)]
    tmp = st.with_suffix('.tmp')
    json.dump(s, open(tmp, 'w'))
    os.replace(tmp, st)
    print(d.name, old, '->', len(s['peaks']), 'dur', s.get('duration'))
