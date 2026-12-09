"""Bake a finished job into a static page (jobs/<id>/demo.html) that works without the server,
e.g. through Jupyter's /files/ route: /files/workspace/site/jobs/<id>/demo.html"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
job = sys.argv[1]
d = ROOT / 'jobs' / job
S = json.load(open(d / 'status.json'))
assert S.get('state') == 'done', S.get('state')
src = next(d.glob('source.*'))
web = d / 'web.mp4'
if not web.exists():  # moov atom to the front so the browser can start playing without the whole file
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-c', 'copy', '-movflags', '+faststart', str(web)], check=True)
src = web.name
h = (ROOT / 'index.html').read_text(encoding='utf-8')
a = "$('v').src = 'video/' + job;"
b = "if (location.hash.length > 1) poll(location.hash.slice(1));"
assert a in h and b in h
h = h.replace(a, "$('v').src = job;").replace(b, f"show({json.dumps(src)}, {json.dumps(S, ensure_ascii=False)});")
(d / 'demo.html').write_text(h, encoding='utf-8')
print('/files' + str(d / 'demo.html'))
