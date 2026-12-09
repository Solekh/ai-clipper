import re, sys
from pathlib import Path

site = Path(sys.argv[1])
app = (site / 'app.py').read_text(encoding='utf-8')
assert 'LINK_TOKEN' not in app, 'already patched'

app = app.replace(
    "LOCK = threading.Lock()",
    "LINK_TOKEN = (ROOT / 'link_token.txt').read_text(encoding='utf-8').strip() if (ROOT / 'link_token.txt').exists() else ''\n"
    "YT_RE = re.compile(r'^(?:https?://)?(?:www\\.|m\\.|music\\.)?(?:youtube\\.com/(?:watch\\?(?:.*&)?v=|shorts/|live/|embed/)|youtu\\.be/)([A-Za-z0-9_-]{11})')\n"
    "LINK_WAIT = 600  # a link nobody picks up in 10 min means the laptop downloader is offline\n"
    "LOCK = threading.Lock()", 1)

app, k = re.subn(r"\n([ \t]+)(return self\._send\(404, \{'error': 'not found'\}\)\n\s*def _video)",
                 lambda m: "\n" + m.group(1) + "if p[-1] == 'linkq':\n" + m.group(1) + "    return self._linkq()\n" + m.group(1) + m.group(2),
                 app, count=1)
assert k == 1, 'do_GET anchor'
assert "self._clip_request(parts[1])\n" in app and "\n    def do_POST(self):" in app and "LINK_TOKEN = " in app

app = app.replace(
    "            return self._clip_request(parts[1])\n",
    "            return self._clip_request(parts[1])\n"
    "        if self.path.split('?')[0].rstrip('/').endswith('/link'):\n"
    "            return self._link()\n"
    "        if len(parts) == 2 and parts[0] in ('linkup', 'linkfail') and VID_RE.match(parts[1]):\n"
    "            return self._linkup(parts[1], parts[0] == 'linkfail')\n", 1)

methods = '''
    def _auth(self):
        import hmac
        return bool(LINK_TOKEN) and hmac.compare_digest(self.headers.get('X-Token', ''), LINK_TOKEN)

    def _link_jobs(self):
        out = []
        for d in JOBS.iterdir():
            if (d / 'status.json').exists():
                s = read_status(d.name)
                if s.get('state') in ('link', 'downloading'):
                    out.append((d.name, s))
        return out

    def _link(self):
        n = int(self.headers.get('Content-Length', 0))
        if n <= 0 or n > 4096:
            return self._send(400, {'error': 'bad request'})
        try:
            url = str(json.loads(self.rfile.read(n)).get('url', '')).strip()
        except Exception:
            return self._send(400, {'error': 'bad request'})
        m = YT_RE.match(url)
        if not m:
            return self._send(400, {'error': 'please paste a YouTube video link (youtube.com/watch?v=... or youtu.be/...)'})
        if not LINK_TOKEN:
            return self._send(503, {'error': 'YouTube links are not available right now, please upload the file'})
        if Q.qsize() >= MAX_QUEUE or len(self._link_jobs()) >= MAX_QUEUE:
            return self._send(503, {'error': 'the server is busy, please try again later'})
        job = uuid.uuid4().hex[:12]
        (JOBS / job).mkdir()
        status(job, state='link', yt=m.group(1), name='youtube.com/watch?v=' + m.group(1), created=time.time(),
               log=['waiting for the YouTube downloader'])
        return self._send(200, {'job': job})

    def _linkq(self):
        if not self._auth():
            return self._send(403, {'error': 'forbidden'})
        now, best = time.time(), None
        for job, s in self._link_jobs():
            if s['state'] == 'link':
                if now - s.get('created', now) > LINK_WAIT:
                    status(job, state='error', error='the YouTube downloader is offline right now, please try again later or upload the file')
                elif best is None or s['created'] < best[1]:
                    best = (job, s['created'], s.get('yt'))
            elif now - s.get('claimed', now) > 3600:
                status(job, state='error', error='the YouTube download took too long')
        if best is None:
            return self._send(200, {'job': None})
        status(best[0], state='downloading', claimed=now)
        log(best[0], 'downloading from YouTube')
        return self._send(200, {'job': best[0], 'yt': best[2]})

    def _linkup(self, job, fail):
        if not self._auth():
            return self._send(403, {'error': 'forbidden'})
        d = JOBS / job
        s = read_status(job) if (d / 'status.json').exists() else {}
        if s.get('state') != 'downloading':
            return self._send(409, {'error': 'this job is not waiting for a download'})
        n = int(self.headers.get('Content-Length', 0))
        if fail:
            msg = self.rfile.read(min(max(n, 0), 2000)).decode('utf-8', 'replace')
            status(job, state='error', error='YouTube download failed: ' + msg[:300])
            return self._send(200, {'ok': True})
        if n <= 0 or n > MAX_BYTES:
            status(job, state='error', error='the downloaded video is empty or larger than 3 GB')
            return self._send(400, {'error': 'bad size'})
        with open(d / 'source.mp4', 'wb') as out:
            left = n
            try:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    out.write(chunk)
                    left -= len(chunk)
            except OSError:
                pass
        if left > 0:
            (d / 'source.mp4').unlink(missing_ok=True)
            status(job, state='error', error='the YouTube download was interrupted')
            return self._send(400, {'error': 'incomplete'})
        title = self.headers.get('X-Title', '')[:600]
        status(job, state='queued', **({'name': title} if title else {}))
        log(job, 'downloaded from YouTube')
        Q.put(job)
        return self._send(200, {'job': job})

    def do_POST(self):'''
app = app.replace("\n    def do_POST(self):", methods, 1)
(site / 'app.py').write_text(app, encoding='utf-8')

html = (site / 'index.html').read_text(encoding='utf-8')
assert 'linkForm' not in html
form = ('</label>\n<form id="linkForm" style="max-width:760px;margin:14px auto 0;display:flex;gap:10px">'
        '<input id="ytUrl" type="text" placeholder="…or paste a YouTube link" autocomplete="off" '
        'style="flex:1;padding:12px 16px;border-radius:999px;border:1px solid #ccc;font:inherit">'
        '<button type="submit" style="padding:12px 20px;border-radius:999px;border:0;background:#f03;color:#fff;font:inherit;font-weight:600;cursor:pointer">'
        'Analyse link</button></form>\n<div id="uploadErr"')
html = re.sub(r'</label>\s*<div id="uploadErr"', lambda _: form, html, count=1)
assert 'linkForm' in html, 'form anchor not found'
js = '''$('linkForm').addEventListener('submit', async ev => {
  ev.preventDefault();
  const url = $('ytUrl').value.trim();
  if (!url) return;
  $('uploadErr').classList.add('hidden');
  let r, j = {};
  try { r = await fetch('link', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url})}); j = await r.json(); }
  catch (e) { return uploadError('Network error. Please try again.'); }
  if (!r.ok) return uploadError(j.error || ('Request failed (' + r.status + ').'));
  location.hash = j.job; poll(j.job);
});
// ---------------------------------------------------------------- progress'''
html = html.replace('// ---------------------------------------------------------------- progress', js, 1)
poll_add = '''        if (s.state === 'link' || s.state === 'downloading') {
      setSteps('upload');
      $('stageLabel').textContent = s.state === 'link' ? 'Waiting for the YouTube downloader' : 'Downloading from YouTube';
      $('stage').textContent = `${fmt(sec)} elapsed`;
      $('pbar').style.width = (s.state === 'link' ? 3 : 8) + '%';
    }
    if (s.state === 'queued') {'''
assert html.count("if (s.state === 'queued') {") == 1
html = re.sub(r"[ \t]*if \(s\.state === 'queued'\) \{", lambda _: poll_add, html, count=1)
(site / 'index.html').write_text(html, encoding='utf-8')
print('patched OK')
