"""AI Clipper site, v2: the model trained on 50 videos, plus clip cutting.

Upload a video -> predicted replay curve over the player -> cut the best moments into clips.
The v1 site (site/app.py, model trained on 380 videos) is not touched; this one runs next to it.
Page: site/v2_ui/index.html. Standard library HTTP server, listens on 127.0.0.1 only.

    python site/v2/app.py --port 8091
"""
import argparse
import json
import queue
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
PAGE = ROOT.parent / 'v2_ui' / 'index.html'
JOBS = ROOT / 'jobs'
MAX_BYTES = 3 * 1024 ** 3
KEEP_DAYS = 3
JOB_RE = re.compile(r'^[0-9a-f]{12}$')
FILE_RE = re.compile(r'^clip_\d{2}\.(mp4|srt)$')
VIDEO_TYPES = {'.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska',
               '.srt': 'application/x-subrip'}

sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(ROOT))
import clips  # noqa: E402
import features as FX  # noqa: E402
import media  # noqa: E402
from model import ReplayModel  # noqa: E402

probe = media.install(FX)
MODEL = ReplayModel()
TASKS = queue.Queue()
LOCK = threading.Lock()


class Job:
    def __init__(self, job_id):
        self.id = job_id
        self.dir = JOBS / job_id

    @property
    def source(self):
        return next(self.dir.glob('source.*'))

    def read(self):
        with LOCK:
            return json.loads((self.dir / 'status.json').read_text(encoding='utf-8'))

    def update(self, **values):
        with LOCK:
            path = self.dir / 'status.json'
            status = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
            status.update(values)
            path.write_text(json.dumps(status, ensure_ascii=False), encoding='utf-8')
            return status

    def log(self, message, key='log'):
        status = self.read()
        self.update(**{key: status.get(key, []) + [time.strftime('%H:%M:%S ') + message.strip()]})


def analyse(job):
    job.update(state='running', started=time.time())
    t0 = time.time()
    duration, width, height, has_audio = probe(job.source)
    if not has_audio:
        raise ValueError('this video has no sound track; the model needs sound and speech')
    if width == 0:
        raise ValueError('this file has no picture')
    raw, _, face_track = FX.extract_raw(job.source, job.dir / 'audio.wav', job.dir / 'transcript.json',
                                        chat_path=None, with_visual=True, log=job.log)
    job.log('score (model trained on 50 videos)')
    scores = MODEL.score(raw)
    smoothed, moments = clips.find(scores, MODEL.threshold)
    raw.to_csv(job.dir / 'features.csv', index=False)
    pd.DataFrame({'piece': raw.piece, 'start_sec': raw.piece * 10, 'score': scores.round(4),
                  'smoothed': smoothed.round(4)}).to_csv(job.dir / 'scores.csv', index=False)
    (job.dir / 'face_track.json').write_text(json.dumps([[float(t), float(x)] for t, x in face_track]))
    job.update(state='done', curve=clips.curve(smoothed, duration), peaks=clips.peaks(moments),
               duration=duration, size=[width, height], seconds=round(time.time() - t0, 1),
               model={'videos': MODEL.meta['videos'], 'threshold': MODEL.threshold})


def cut(job):
    status = job.read()
    opts = status['clips_opts']
    job.update(clips_state='running', clips_started=int(time.time()), clips_log=[], clips_error=None)
    t0 = time.time()
    scores = pd.read_csv(job.dir / 'scores.csv').score.to_numpy(float)
    transcript = json.loads((job.dir / 'transcript.json').read_text(encoding='utf-8'))
    face_track = json.loads((job.dir / 'face_track.json').read_text())
    made = clips.make(job.dir, scores, MODEL.threshold, transcript, face_track, status['duration'],
                      status['size'], opts['count'], opts['format'] == 'vertical', opts['subtitles'],
                      log=lambda m: job.log(m, 'clips_log'))
    job.update(clips_state='done', clips=made, clips_seconds=round(time.time() - t0, 1))


def worker():
    while True:
        kind, job = TASKS.get()
        try:
            (analyse if kind == 'analyse' else cut)(job)
        except Exception as e:
            traceback.print_exc()
            if kind == 'analyse':
                job.update(state='error', error=str(e)[:500])
            else:
                job.update(clips_state='error', clips_error=str(e)[:500])


def remove_old_jobs():
    limit = time.time() - KEEP_DAYS * 86400
    for d in JOBS.iterdir():
        if d.is_dir() and d.stat().st_mtime < limit:
            shutil.rmtree(d, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _parts(self):
        return [p for p in unquote(self.path.split('?')[0]).split('/') if p]

    def _json(self, code, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _job(self, job_id):
        job = Job(job_id) if JOB_RE.match(job_id) else None
        return job if job and (job.dir / 'status.json').exists() else None

    def do_GET(self):
        parts = self._parts()
        if not parts or parts[-1] == 'index.html':
            data = PAGE.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if len(parts) >= 2 and parts[-2] == 'status' and self._job(parts[-1]):
            return self._json(200, {**self._job(parts[-1]).read(), 'queue': TASKS.qsize()})
        if len(parts) >= 2 and parts[-2] == 'video' and self._job(parts[-1]):
            return self._file(self._job(parts[-1]).source)
        if len(parts) >= 3 and parts[-3] == 'clips' and self._job(parts[-2]) and FILE_RE.match(parts[-1]):
            path = self._job(parts[-2]).dir / 'clips' / parts[-1]
            if path.exists():
                return self._file(path, download='dl=1' in self.path)
        return self._json(404, {'error': 'not found'})

    def _file(self, path, download=False):
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get('Range')
        if rng and rng.startswith('bytes=') and not download:
            a, _, b = rng[6:].split(',')[0].partition('-')
            start = int(a) if a else max(0, size - int(b))
            end = min(int(b) if a and b else size - 1, size - 1)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)
        self.send_header('Content-Type', VIDEO_TYPES.get(path.suffix.lower(), 'application/octet-stream'))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if download:
            self.send_header('Content-Disposition', f'attachment; filename="{path.name}"')
        self.end_headers()
        with open(path, 'rb') as fh:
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
        parts = self._parts()
        if parts and parts[-1] == 'upload':
            return self._upload()
        if len(parts) >= 2 and parts[-2] == 'clip' and self._job(parts[-1]):
            return self._clip(self._job(parts[-1]))
        return self._json(404, {'error': 'not found'})

    def _upload(self):
        size = int(self.headers.get('Content-Length', 0))
        name = Path(unquote(self.headers.get('X-Filename', 'video.mp4'))).name
        ext = Path(name).suffix.lower()
        if ext not in ('.mp4', '.webm', '.mov', '.mkv'):
            return self._json(400, {'error': 'Please choose a video file: .mp4, .webm, .mov or .mkv.'})
        if size <= 0 or size > MAX_BYTES:
            return self._json(400, {'error': 'The file is empty or larger than 3 GB.'})
        job = Job(uuid.uuid4().hex[:12])
        job.dir.mkdir()
        with open(job.dir / ('source' + ext), 'wb') as out:
            left = size
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        job.update(state='queued', name=name[:200], created=time.time(), log=[])
        TASKS.put(('analyse', job))
        return self._json(200, {'job': job.id})

    def _clip(self, job):
        status = job.read()
        if status.get('state') != 'done':
            return self._json(400, {'error': 'The video is not analysed yet.'})
        if status.get('clips_state') in ('queued', 'running'):
            return self._json(400, {'error': 'Clips for this video are already being made.'})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        except ValueError:
            return self._json(400, {'error': 'Bad request.'})
        opts = {'count': int(np.clip(int(body.get('count', 3)), 1, 10)),
                'format': 'original' if body.get('format') == 'original' else 'vertical',
                'subtitles': bool(body.get('subtitles', True))}
        job.update(clips_state='queued', clips_opts=opts, clips_log=[])
        TASKS.put(('clip', job))
        return self._json(200, {'ok': True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8091)
    args = ap.parse_args()
    JOBS.mkdir(exist_ok=True)
    remove_old_jobs()
    threading.Thread(target=worker, daemon=True).start()
    meta = MODEL.meta
    print(f"model: {meta['name']} {meta['stage']}, {meta['videos']} videos, threshold {MODEL.threshold:.3f}; "
          f"serving on http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
