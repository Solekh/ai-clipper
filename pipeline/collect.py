"""
Step 1 - collect videos.

Reads YouTube links from data/urls.txt (one per line) and, for each video:
  * saves metadata + the "Most replayed" heatmap  -> data/meta/<id>.json
  * downloads the video (max 480p, mp4)            -> data/raw/<id>.mp4
  * downloads the live-chat replay if it exists    -> data/raw/<id>.live_chat.json
Videos without a heatmap or with the wrong length are skipped (logged, not downloaded).
Everything is written to data/collection_log.csv so you can report dataset statistics.

Usage:
  python collect.py                     # all links in data/urls.txt
  python collect.py --urls my_list.txt  # another list
  python collect.py --meta-only         # only check which videos have a heatmap (fast)
"""
import argparse
import csv
import json
import time

import yt_dlp

from config import DATA, META_DIR, RAW_DIR, MIN_MINUTES, MAX_MINUTES, ytdlp_opts


def get_info(url):
    with yt_dlp.YoutubeDL(ytdlp_opts(skip_download=True, quiet=True, no_warnings=True)) as ydl:
        return ydl.extract_info(url, download=False)


SKIP_CATEGORIES = ["sponsor", "selfpromo", "interaction", "intro", "outro", "preview"]


def sponsor_segments(info):
    """Ad / intro / outro segments marked by viewers in the SponsorBlock database (via yt-dlp).
    labels.py marks these pieces as 'ignore', so 'skip to after the ad' spikes are not highlights."""
    try:
        from yt_dlp.postprocessor.sponsorblock import SponsorBlockPP
        with yt_dlp.YoutubeDL(ytdlp_opts(quiet=True, no_warnings=True)) as ydl:
            _, out = SponsorBlockPP(ydl, categories=SKIP_CATEGORIES).run(dict(info))
        return [dict(start=c["start_time"], end=c["end_time"], category=c["category"])
                for c in out.get("sponsorblock_chapters") or []]
    except Exception as e:                       # SponsorBlock down / not reachable: just skip it
        print(f"   (SponsorBlock not available: {e})")
        return []


def download(url):
    opts = {
        "format": "bv*[height<=480][ext=mp4]+ba[ext=m4a]/b[height<=480]/bv*[height<=480]+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(RAW_DIR / "%(id)s.%(ext)s"),
        "writesubtitles": True,
        "subtitleslangs": ["live_chat"],        # chat replay of past livestreams
        "quiet": True, "no_warnings": True,
        "retries": 3,
    }
    with yt_dlp.YoutubeDL(ytdlp_opts(**opts)) as ydl:
        ydl.download([url])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default=str(DATA / "urls.txt"))
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--min-minutes", type=float, default=MIN_MINUTES)
    ap.add_argument("--max-minutes", type=float, default=MAX_MINUTES)
    args = ap.parse_args()
    if args.min_minutes < 0 or args.max_minutes < args.min_minutes:
        ap.error("duration limits must be non-negative and max must be >= min")

    urls = [u.strip() for u in open(args.urls, encoding="utf-8") if u.strip() and not u.startswith("#")]
    log_path = DATA / "collection_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["url", "video_id", "status", "minutes", "views", "was_live", "has_chat_file"])
        for i, url in enumerate(urls, 1):
            try:
                info = get_info(url)
            except Exception as e:                       # private / removed / blocked video
                print(f"[{i}/{len(urls)}] ERROR {url}: {e}")
                log.writerow([url, "", "error", "", "", "", ""])
                continue
            vid, minutes = info["id"], (info.get("duration") or 0) / 60
            meta = {k: info.get(k) for k in ("id", "title", "channel", "channel_id", "uploader_id",
                                             "duration", "view_count", "live_status", "was_live", "heatmap")}
            meta["skip_segments"] = sponsor_segments(info) if info.get("heatmap") else []
            json.dump(meta, open(META_DIR / f"{vid}.json", "w", encoding="utf-8"), ensure_ascii=False)

            if not info.get("heatmap"):
                status = "skip_no_heatmap"
            elif not (args.min_minutes <= minutes <= args.max_minutes):
                status = "skip_length"
            elif args.meta_only:
                status = "ok_meta_only"
            else:
                if not (RAW_DIR / f"{vid}.mp4").exists():
                    try:
                        download(url)
                    except Exception as e:
                        print(f"   download failed for {url}: {e}")
                        log.writerow([url, vid, "error_download", round(minutes, 1), info.get("view_count"),
                                      info.get("was_live"), ""])
                        continue
                status = "ok"
            has_chat = (RAW_DIR / f"{vid}.live_chat.json").exists()
            print(f"[{i}/{len(urls)}] {status:16s} {vid}  {minutes:5.1f} min  chat={has_chat}  {info.get('title', '')[:50]}")
            log.writerow([url, vid, status, round(minutes, 1), info.get("view_count"), info.get("was_live"), has_chat])
            logf.flush()
            time.sleep(1)                                  # be polite to YouTube


if __name__ == "__main__":
    main()
