"""Build an AI Clipper style dataset from Mr. HiSum (NeurIPS 2023) + YouTube-8M frame features.

No video is downloaded from YouTube. Labels come from mr_hisum.h5 (gtscore = Most Replayed, per second),
features come from the public YouTube-8M frame-level tfrecords (rgb 1024 + audio 128 per second).

  python hisum_build.py --target 2000 --out data_hisum

Output: data_hisum/videos.csv and data_hisum/pieces/<video_id>.npz
(X: pieces x 1280 float16 [rgb mean | audio mean | audio std], heat, label) — the same 10-second
pieces and top-10 % label rule as AI Clipper labels.py.
"""
import argparse
import hashlib
import os
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PIECE_SEC, TOP_SHARE, TRIM_SHARE = 10, 0.10, 0.02
VOCAB = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)] + \
        [chr(c) for c in range(ord("0"), ord("9") + 1)]
MIRROR = os.environ.get("YT8M_MIRROR", "us")


def shard_url(yt8m_file):
    """train0026 -> http://us.data.yt8m.org/2/frame/train/trainaA.tfrecord (see data.yt8m.org/download.py)."""
    part = yt8m_file.rstrip("0123456789")
    idx = int(yt8m_file[len(part):])
    remote = part + VOCAB[idx // len(VOCAB)] + VOCAB[idx % len(VOCAB)]
    return f"http://{MIRROR}.data.yt8m.org/2/frame/{part}/{remote}.tfrecord"


# ------------------------------------------------------------- minimal protobuf / tfrecord reader
def _varint(buf, i):
    out = shift = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if b < 0x80:
            return out, i
        shift += 7


def _fields(buf):
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 2:
            ln, i = _varint(buf, i)
            yield num, buf[i:i + ln]
            i += ln
        elif wt == 0:
            _, i = _varint(buf, i)
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")


def _bytes_of_feature(feat):
    """Feature{bytes_list=1{value=1}} -> list of bytes."""
    return [v for num, bl in _fields(feat) if num == 1 for n2, v in _fields(bl) if n2 == 1]


def _map(buf):
    """map<string, X> encoded as repeated entry{key=1, value=2}."""
    out = {}
    for num, entry in _fields(buf):
        if num != 1:
            continue
        k = v = None
        for n2, x in _fields(entry):
            if n2 == 1:
                k = x.decode()
            elif n2 == 2:
                v = x
        out[k] = v
    return out


def read_sequence_examples(path):
    """Yield (id, rgb[T,1024] uint8, audio[T,128] uint8) from a YT8M frame-level tfrecord."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (ln,) = struct.unpack("<Q", head[:8])
            rec = f.read(ln)
            f.read(4)
            ctx = flists = b""
            for num, x in _fields(rec):
                if num == 1:
                    ctx = x
                elif num == 2:
                    flists = x
            cmap = _map(ctx)
            vid = _bytes_of_feature(cmap["id"])[0].decode() if "id" in cmap else None
            fmap = _map(flists)
            seq = {}
            for name in ("rgb", "audio"):
                frames = [b for num, feat in _fields(fmap.get(name, b"")) if num == 1 for b in _bytes_of_feature(feat)]
                seq[name] = np.frombuffer(b"".join(frames), np.uint8).reshape(len(frames), -1) if frames else None
            yield vid, seq["rgb"], seq["audio"]


def dequantize(x):
    return x.astype(np.float32) * 4.0 / 255.0 - 2.0


# ------------------------------------------------------------- labels (same rule as AI Clipper labels.py)
def make_labels(heat):
    n = len(heat)
    keep = np.ones(n, bool)
    n_trim = max(1, int(n * TRIM_SHARE))
    keep[:n_trim] = keep[-n_trim:] = False
    kept = np.flatnonzero(keep)
    n_top = max(1, int(round(TOP_SHARE * len(kept))))
    label = np.zeros(n, np.int8)
    label[kept[np.argsort(-heat[kept], kind="stable")[:n_top]]] = 1
    label[~keep] = -1
    return label


def pieces(rgb, audio, gtscore):
    t = min(len(rgb), len(audio), len(gtscore))
    n = t // PIECE_SEC
    if n < 6:
        return None
    rgb, audio, g = dequantize(rgb[:n * PIECE_SEC]), dequantize(audio[:n * PIECE_SEC]), np.asarray(gtscore[:n * PIECE_SEC], float)
    r = rgb.reshape(n, PIECE_SEC, -1)
    a = audio.reshape(n, PIECE_SEC, -1)
    X = np.concatenate([r.mean(1), a.mean(1), a.std(1)], axis=1).astype(np.float16)
    heat = g.reshape(n, PIECE_SEC).mean(1)
    return X, heat.astype(np.float32), make_labels(heat)


def download(url, dest, tries=4):
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception as e:  # network hiccup: retry
            print(f"  download failed ({e}), retry {k + 1}/{tries}", flush=True)
            time.sleep(5 * (k + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="dataset/mr_hisum.h5")
    ap.add_argument("--meta", default="dataset/metadata.csv")
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--min-sec", type=int, default=120)
    ap.add_argument("--out", default="data_hisum")
    ap.add_argument("--tmp", default="yt8m_tmp")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out, tmp = Path(args.out), Path(args.tmp)
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.meta)
    meta = meta[meta.duration >= args.min_sec]
    h5 = h5py.File(args.h5, "r")
    meta = meta[meta.video_id.isin(set(h5.keys()))]
    print(f"{len(meta):,} Mr. HiSum videos usable (>= {args.min_sec}s, present in h5)", flush=True)

    # shards with the most Mr. HiSum videos first -> fewest GB to download for the target
    order = meta.groupby("yt8m_file").size().sort_values(ascending=False)
    done_path = out / "videos.csv"
    rows = pd.read_csv(done_path).to_dict("records") if done_path.exists() else []
    done_shards = {r["yt8m_file"] for r in rows}
    todo = [(s, n) for s, n in order.items() if s not in done_shards]
    pool = ThreadPoolExecutor(args.workers)
    futures = {}

    def fetch(shard):
        local = tmp / f"{shard}.tfrecord"
        return local if download(shard_url(shard), local) else None

    for i, (shard, n_in_shard) in enumerate(todo):
        for s2, _ in todo[i:i + args.workers]:
            if s2 not in futures:
                futures[s2] = pool.submit(fetch, s2)
        if len(rows) >= args.target:
            break
        want = meta[meta.yt8m_file == shard].drop_duplicates("random_id").set_index("random_id")
        t0 = time.time()
        local = futures.pop(shard).result()
        if local is None:
            print(f"skip {shard}: download failed", flush=True)
            continue
        got = 0
        for rid, rgb, audio in read_sequence_examples(local):
            if rid not in want.index or rgb is None or audio is None:
                continue
            m = want.loc[rid]
            res = pieces(rgb, audio, h5[m.video_id]["gtscore"][()])
            if res is None:
                continue
            X, heat, label = res
            np.savez_compressed(out / "pieces" / f"{m.video_id}.npz", X=X, heat=heat, label=label)
            rows.append(dict(video_id=m.video_id, youtube_id=m.youtube_id, yt8m_file=shard,
                             duration=int(m.duration), views=int(m.views), n_pieces=len(label)))
            got += 1
        local.unlink(missing_ok=True)
        pd.DataFrame(rows).to_csv(done_path, index=False)
        print(f"{shard}: {got}/{n_in_shard} videos, total {len(rows)}/{args.target}, {time.time() - t0:.0f}s", flush=True)
    for f in futures.values():
        f.cancel()
    pool.shutdown(wait=True)
    for leftover in tmp.glob("*.tfrecord"):
        leftover.unlink()
    print(f"done: {len(rows)} videos -> {out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
