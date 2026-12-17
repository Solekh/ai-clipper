"""AI Clipper demo site: upload a video -> predicted Most Replayed heatmap over the player's scrollbar.

Runs on the GPU box, standard library HTTP server (no extra packages). Listens on 127.0.0.1 only.
    /venv/main/bin/python app.py --port 8090
"""
import argparse, json, os, queue, re, sys, threading, time, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import numpy as np, pandas as pd, xgboost as xgb

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / 'jobs'
AIP = Path(os.environ.get('AI_PROJECT_DIR', ROOT.parent / 'pipeline'))
MAX_BYTES = 3 * 1024 ** 3
JOBS.mkdir(exist_ok=True)
sys.path.insert(0, str(AIP))
sys.path.insert(0, str(ROOT))
from mr_features import build_features  # noqa: E402

MODEL = xgb.XGBRegressor()
MODEL.load_model(str(ROOT / 'model.json'))
META = json.load(open(ROOT / 'model_meta.json'))
Q = queue.Queue()
VID_RE = re.compile(r'^[0-9a-f]{12}$')


def status(job, **kw):
    p = JOBS / job / 'status.json'
    s = json.load(open(p)) if p.exists() else {}
    s.update(kw)
    json.dump(s, open(p, 'w'), ensure_ascii=False)
    return s


def log(job, msg):
    s = json.load(open(JOBS / job / 'status.json'))
    s.setdefault('log', []).append(time.strftime('%H:%M:%S ') + msg.strip())
    json.dump(s, open(JOBS / job / 'status.json', 'w'), ensure_ascii=False)


def curve_from_pieces(score, duration, points=100):
    s = pd.Series(score).rolling(3, center=True, min_periods=1).mean().values
    n = len(s)
    idx = np.minimum(((np.arange(points) + 0.5) / points * duration // 10).astype(int), n - 1)
    c = s[idx]
    c = (c - c.min()) / max(c.max() - c.min(), 1e-9)
    order = np.argsort(-s)
    peaks = []
    for i in order:
        if all(abs(i - j) * 10 >= 60 for j in peaks):
            peaks.append(int(i))
        if len(peaks) == 3:
            break
    return [round(float(x), 4) for x in c], [{'start': j * 10, 'end': j * 10 + 10} for j in sorted(peaks)]


def process(job):
    import features as FX  # AI-project feature extractor (same code that built the training data)
    d = JOBS / job
    src = next(d.glob('source.*'))
    status(job, state='running', started=time.time())
    t0 = time.time()
    duration = FX.probe(src)[0]
    raw, _, _ = FX.extract_raw(src, d / 'audio.wav', d / 'transcript.json', chat_path=None,
                               with_visual=True, log=lambda m: log(job, m))
    raw.insert(0, 'video_id', job)
    X, F = build_features(raw)
    assert F == META['features'], 'feature mismatch'
    score = MODEL.predict(X[F].values)
    curve, peaks = curve_from_pieces(score, duration)
    pd.DataFrame({'piece': raw.piece, 'start_sec': raw.piece * 10, 'score': score}).to_csv(d / 'scores.csv', index=False)
    status(job, state='done', curve=curve, peaks=peaks, duration=duration, seconds=round(time.time() - t0, 1))


def worker():
    while True:
        job = Q.get()
        try:
            process(job)
        except Exception as e:
            traceback.print_exc()
            status(job, state='error', error=str(e)[:500])


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        p = self.path.split('?')[0].rstrip('/').split('/')[-2:]
        if p[-1] in ('', 'index.html') or self.path.split('?')[0].rstrip('/') == '':
            return self._send(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if len(p) == 2 and p[0] == 'status' and VID_RE.match(p[1]):
            f = JOBS / p[1] / 'status.json'
            if not f.exists():
                return self._send(404, {'error': 'not found'})
            s = json.load(open(f))
            s['queue'] = Q.qsize()
            return self._send(200, s)
        if len(p) == 2 and p[0] == 'video' and VID_RE.match(p[1]):
            return self._video(p[1])
        return self._send(404, {'error': 'not found'})

    def _video(self, job):
        files = list((JOBS / job).glob('source.*'))
        if not files:
            return self._send(404, {'error': 'not found'})
        f = files[0]
        size = f.stat().st_size
        ctype = {'.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska'}.get(f.suffix.lower(), 'application/octet-stream')
        rng = self.headers.get('Range')
        start, end = 0, size - 1
        if rng and rng.startswith('bytes='):
            a, _, b = rng[6:].split(',')[0].partition('-')
            start = int(a) if a else max(0, size - int(b))
            end = int(b) if a and b else size - 1
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        self.end_headers()
        with open(f, 'rb') as fh:
            fh.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not self.path.split('?')[0].rstrip('/').endswith('upload'):
            return self._send(404, {'error': 'not found'})
        n = int(self.headers.get('Content-Length', 0))
        name = self.headers.get('X-Filename', 'video.mp4')
        ext = Path(name).suffix.lower()
        if ext not in ('.mp4', '.webm', '.mov', '.mkv'):
            return self._send(400, {'error': 'нужен видеофайл .mp4 / .webm / .mov / .mkv'})
        if n <= 0 or n > MAX_BYTES:
            return self._send(400, {'error': 'файл пустой или больше 3 ГБ'})
        job = uuid.uuid4().hex[:12]
        d = JOBS / job
        d.mkdir()
        with open(d / ('source' + ext), 'wb') as out:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        status(job, state='queued', name=Path(name).name[:200], created=time.time(), log=[])
        Q.put(job)
        return self._send(200, {'job': job})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8090)
    args = ap.parse_args()
    threading.Thread(target=worker, daemon=True).start()
    print(f'model: {META["videos"]} videos, {len(META["features"])} features; serving on 127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()
