"""Moments and clips for the v2 site, made with the same helpers as pipeline/clip.py.

A moment is a run of pieces whose smoothed score is above the model's threshold (tuned on
validation videos during training). If the user asks for more clips than there are moments,
the best remaining peaks (at least 60 s apart, like v1) fill the rest.
"""
import subprocess
from pathlib import Path

import numpy as np

from clip import clip_bounds, export_short, remove_overlaps, write_srt
from config import PIECE_SEC, TRIM_SHARE
from metrics import find_moments, pick_moments, smooth

GAP_SEC = 60


def find(scores, threshold, count=None):
    """Smoothed scores and the moments, best first."""
    smoothed = smooth(scores)
    keep = np.ones(len(smoothed), bool)
    trim = max(1, int(len(smoothed) * TRIM_SHARE))
    keep[:trim] = keep[-trim:] = False
    moments = find_moments(smoothed, threshold, keep)
    wanted = count or max(3, len(moments))
    if len(moments) < wanted:
        taken = {p for m in moments for p in range(m['first'], m['last'] + 1)}
        for peak in pick_moments(smoothed, keep, wanted * 3, gap_pieces=GAP_SEC // PIECE_SEC):
            if len(moments) >= wanted:
                break
            if all(abs(peak - p) * PIECE_SEC >= GAP_SEC for p in taken):
                moments.append(dict(first=peak, last=peak, peak=peak, score=float(smoothed[peak])))
                taken.add(peak)
    return smoothed, moments[:wanted]


def curve(smoothed, duration, points=100):
    """The heat curve the player draws: `points` values between 0 and 1 over the whole video."""
    idx = np.minimum(((np.arange(points) + 0.5) / points * duration // PIECE_SEC).astype(int), len(smoothed) - 1)
    c = smoothed[idx]
    c = (c - c.min()) / max(c.max() - c.min(), 1e-9)
    return [round(float(x), 4) for x in c]


def peaks(moments):
    return [{'start': m['first'] * PIECE_SEC, 'end': (m['last'] + 1) * PIECE_SEC} for m in moments]


def export_original(video, start, end, srt, out, subtitles):
    vf = []
    if subtitles and Path(srt).stat().st_size > 0:
        vf = ['-vf', f"subtitles={Path(srt).name}:force_style='FontSize=18,Bold=1,Outline=2,Shadow=0,MarginV=30'"]
    cmd = ['ffmpeg', '-y', '-v', 'error', '-ss', f'{start:.2f}', '-to', f'{end:.2f}', '-i', str(Path(video).resolve()),
           *vf, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-c:a', 'aac', '-b:a', '128k',
           '-movflags', '+faststart', Path(out).name]
    subprocess.run(cmd, check=True, cwd=Path(out).parent)


def make(job_dir, scores, threshold, transcript, face_track, duration, size, count, vertical, subtitles, log):
    """Cut `count` clips into job_dir/clips and describe them for the page."""
    out_dir = job_dir / 'clips'
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.iterdir():
        old.unlink()
    _, moments = find(scores, threshold, count)
    above = sum(m['score'] >= threshold for m in moments)
    log(f'{above} of {len(moments)} moments pass the model threshold {threshold:.2f}, the rest are the next best peaks')
    planned = remove_overlaps([dict(rank=r, start=a, end=b, moment=m) for r, m in enumerate(moments, 1)
                               for a, b in [clip_bounds(m, transcript, duration)]])
    if len(planned) < count:
        log(f'{len(planned)} of {count} clips fit: the others would overlap them (video is too short)')
    video = next(job_dir.glob('source.*'))
    width, height = size
    clips = []
    for i, c in enumerate(sorted(planned, key=lambda c: c['rank']), 1):
        start, end = round(c['start'], 2), round(c['end'], 2)
        name = f"clip_{c['rank']:02d}"
        srt = out_dir / f'{name}.srt'
        words = write_srt(transcript, start, end, srt)
        log(f'clip {i}/{len(planned)}: {start:.0f}-{end:.0f} s')
        if vertical:
            track = [x for t, x in face_track if start <= t <= end]
            face_x = float(np.median(track)) if track else 0.5
            cut = lambda subs: export_short(video, start, end, face_x, srt, out_dir / f'{name}.mp4', width, height, subs)
        else:
            cut = lambda subs: export_original(video, start, end, srt, out_dir / f'{name}.mp4', subs)
        try:
            cut(subtitles)
        except subprocess.CalledProcessError:
            if not subtitles:
                raise
            log('  subtitles could not be burned in on this machine, clip made without them (SRT file is kept)')
            cut(False)
        text = ' '.join(s['text'].strip() for s in transcript['segments'] if start <= s['start'] < end)
        clips.append(dict(rank=c['rank'], file=f'{name}.mp4', srt=f'{name}.srt' if words else None,
                          start=start, end=end, score=round(c['moment']['score'], 4), text=text[:160]))
    return clips
