import re, sys, json, glob
from pathlib import Path

S = Path('/home/ubuntu/clipper-site/site')

cp = S / 'clipper.py'
t = cp.read_text(encoding='utf-8')
old = """        if all(abs(i - j) * PIECE_SEC >= gap_sec for j in peaks):
            peaks.append(int(i))
            if len(peaks) == k:
                break
    return [(p, float(s[p])) for p in peaks], s
"""
new = """        if all(abs(i - j) * PIECE_SEC >= gap_sec for j in peaks):
            peaks.append(int(i))
    v = s[keep] if keep.any() else s
    lo, hi = float(v.min()), float(v.max())

    def local(i):
        return (i == 0 or s[i] >= s[i - 1]) and (i == n - 1 or s[i] >= s[i + 1])

    tops = [p for p in peaks if local(p)]
    peaks = tops + [p for p in peaks if not local(p)]
    if k is None:
        strong = sum((s[p] - lo) >= AUTO_LEVEL * max(hi - lo, 1e-9) for p in tops)
        cap = max(AUTO_MIN, min(AUTO_MAX, n * PIECE_SEC // 60))
        k = int(min(cap, max(AUTO_MIN, strong)))
    peaks = peaks[:k]
    return [(p, float(s[p])) for p in peaks], s
"""
assert t.count(old) == 1, 'clipper loop not found'
t = t.replace(old, new)
anchor = 'def pick_peaks(score, k, gap_sec=PEAK_GAP_SEC):'
assert t.count(anchor) == 1
t = t.replace(anchor, (
    "# k=None: as many moments as stand out (local maxima in the top half of the video's score range),\n"
    "# at least AUTO_MIN, at most one per minute of video and AUTO_MAX.\n"
    "AUTO_MIN, AUTO_MAX, AUTO_LEVEL = 3, 10, 0.5\n\n\n" + anchor))
cp.write_text(t, encoding='utf-8')

ap = S / 'app.py'
t = ap.read_text(encoding='utf-8')
pat = re.compile(r"( +)order = np\.argsort\(-s\)\n.*?(?=\1return \[round\(float\(x\), 4\) for x in c\])", re.S)
m = pat.search(t)
assert m, 'app peaks loop not found'
ind = m.group(1)
t = t[:m.start()] + (f"{ind}import clipper\n{ind}peaks = [p for p, _ in clipper.pick_peaks(score, None)[0]]\n") + t[m.end():]
ap.write_text(t, encoding='utf-8')

ip = S / 'index.html'
t = ip.read_text(encoding='utf-8')
old = 'curve = s.curve; peaks = s.peaks; duration = s.duration;'
assert t.count(old) == 1, 'index anchor not found'
t = t.replace(old, old + " if (!s.clips_opts) $('clipCount').value = peaks.length;")
ip.write_text(t, encoding='utf-8')
print('PATCHED')
