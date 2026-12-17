"""ffmpeg for the v2 site.

The GPU box has ffmpeg and ffprobe on PATH and nothing changes there. On a laptop without them we
use the ffmpeg binary shipped with the imageio-ffmpeg package (put on PATH under the name ffmpeg)
and read duration / streams from ffmpeg's own output, because that package has no ffprobe.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

BIN = Path(__file__).resolve().parent / 'bin'


def ensure_ffmpeg():
    if shutil.which('ffmpeg'):
        return
    import imageio_ffmpeg
    BIN.mkdir(exist_ok=True)
    exe = BIN / ('ffmpeg.exe' if os.name == 'nt' else 'ffmpeg')
    if not exe.exists():
        shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), exe)
    os.environ['PATH'] = str(BIN) + os.pathsep + os.environ['PATH']


def probe_with_ffmpeg(path):
    """Same answer as features.probe: duration (s), video width/height, has audio."""
    out = subprocess.run(['ffmpeg', '-hide_banner', '-i', str(path)], capture_output=True,
                         text=True, errors='replace').stderr
    duration = re.search(r'Duration: (\d+):(\d+):([\d.]+)', out)
    if not duration:
        raise ValueError('not a readable video')
    seconds = int(duration[1]) * 3600 + int(duration[2]) * 60 + float(duration[3])
    video = re.search(r'Stream #\S+.*Video:.*?\b(\d{2,5})x(\d{2,5})\b', out)
    width, height = (int(video[1]), int(video[2])) if video else (0, 0)
    has_audio = re.search(r'Stream #\S+.*Audio:', out) is not None
    return seconds, width, height, has_audio


def install(features_module):
    """Make the pipeline's feature code work on this machine."""
    ensure_ffmpeg()
    if not shutil.which('ffprobe'):
        features_module.probe = probe_with_ffmpeg
    return features_module.probe
