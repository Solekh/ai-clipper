"""Laptop side of AI Clipper "paste a YouTube link".

The site (EC2) cannot download from YouTube: the AWS IP gets a bot check. This script runs on the
laptop, asks the site for queued links, downloads each one at <=480p with yt-dlp over the home
connection and uploads the file back to the site, which then analyses it as a normal upload.

The access token lives in %USERPROFILE%\\.ai-clipper\\link_token.txt (same value as
site/link_token.txt on the server). It is never printed.
"""
import json, os, shutil, sys, tempfile, time, traceback, urllib.error, urllib.parse, urllib.request
from pathlib import Path

import yt_dlp

SITE = os.environ.get('CLIPPER_SITE', 'http://18.215.156.90')
TOKEN_FILE = Path.home() / '.ai-clipper' / 'link_token.txt'
POLL_SEC = 3
MIN_SEC, MAX_SEC = 60, 120 * 60


def req(method, path, data=None, headers=None, timeout=30):
    r = urllib.request.Request(SITE + path, data=data, method=method,
                               headers={'X-Token': TOKEN, **(headers or {})})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read() or b'{}')


FRIENDLY = [
    ('confirm your age', 'This video is age-restricted (18+). YouTube only gives it to signed-in accounts, '
                         'so it cannot be downloaded here. Please try another video.'),
    ('Private video', 'This video is private, so it cannot be downloaded. Please try another video.'),
    ('Video unavailable', 'YouTube says this video is unavailable (deleted or blocked in this region).'),
    ('members-only', 'This video is for channel members only, so it cannot be downloaded.'),
]


def fail(job, msg):
    print(f'[{job}] failed: {msg}', flush=True)
    msg = next((nice for key, nice in FRIENDLY if key.lower() in msg.lower()), msg)
    try:
        req('POST', f'/linkfail/{job}', msg.encode('utf-8')[:1500], {'Content-Type': 'text/plain'})
    except Exception:
        traceback.print_exc()


def ffmpeg_dir():
    if shutil.which('ffmpeg'):
        return None
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def download(job, vid, tmp):
    url = f'https://www.youtube.com/watch?v={vid}'
    opts = {'quiet': True, 'no_warnings': True, 'noprogress': True, 'noplaylist': True, 'js_runtimes': {'node': {}},
            'outtmpl': str(Path(tmp) / 'video.%(ext)s'),
            'format': '18/best[height<=480][ext=mp4]/bv*[height<=480][ext=mp4]+ba[ext=m4a]/best[height<=480]',
            'merge_output_format': 'mp4'}
    ff = ffmpeg_dir()
    if ff:
        opts['ffmpeg_location'] = ff
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=False)
        dur = info.get('duration') or 0
        if info.get('is_live'):
            raise ValueError('live streams are not supported')
        if dur and dur < MIN_SEC:
            raise ValueError('the video is shorter than 1 minute')
        if dur > MAX_SEC:
            raise ValueError('the video is longer than 2 hours')
        print(f'[{job}] {vid}: {info.get("title")!r}, {dur} s', flush=True)
        y.download([url])
    files = [f for f in Path(tmp).iterdir() if f.suffix.lower() in ('.mp4', '.webm', '.mkv') and f.stat().st_size > 0]
    if not files:
        raise ValueError('nothing was downloaded')
    return files[0], info.get('title') or vid


def upload(job, path, title):
    size = path.stat().st_size
    with open(path, 'rb') as f:
        r = urllib.request.Request(SITE + f'/linkup/{job}', data=f, method='POST', headers={
            'X-Token': TOKEN, 'Content-Length': str(size), 'Content-Type': 'application/octet-stream',
            'X-Title': urllib.parse.quote(title[:200])})
        with urllib.request.urlopen(r, timeout=600) as resp:
            return json.loads(resp.read() or b'{}')


def main():
    print(f'AI Clipper link worker: polling {SITE} every {POLL_SEC} s', flush=True)
    while True:
        try:
            r = req('GET', '/linkq', timeout=15)
        except Exception as e:
            print('poll error:', e, flush=True)
            time.sleep(15)
            continue
        job = r.get('job')
        if not job:
            time.sleep(POLL_SEC)
            continue
        tmp = tempfile.mkdtemp(prefix='clipper_')
        try:
            t0 = time.time()
            path, title = download(job, r['yt'], tmp)
            print(f'[{job}] downloaded {path.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f} s, uploading', flush=True)
            print(f'[{job}] site: {upload(job, path, title)}', flush=True)
        except Exception as e:
            fail(job, str(e)[:300])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    if not TOKEN_FILE.exists():
        sys.exit(f'token file missing: {TOKEN_FILE}')
    TOKEN = TOKEN_FILE.read_text(encoding='utf-8').strip()
    main()
