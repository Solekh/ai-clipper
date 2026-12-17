"""
Step 0.9 - find candidate YouTube links automatically and add them to data/urls.txt.

It searches YouTube (through yt-dlp, no API key needed) with many queries in English,
Russian and Uzbek, and keeps only videos that fit the project:
  * 20-90 minutes long (MIN_MINUTES / MAX_MINUTES in config.py)
  * at least 100k views (otherwise YouTube usually shows no "Most replayed" graph)
  * at most 5 videos per channel
  * no highlight compilations / "best moments" / Shorts (those are already cut)
  * about half past livestreams (they have chat replay) and half normal uploads
Links already in data/urls.txt are not added twice.

After this, run  python collect.py --meta-only  : it checks which links really have a heatmap.

Usage:
  python find_links.py                       # aim for 200 links
  python find_links.py --target 300          # more
  python find_links.py --query "football podcast" --query "стрим с подписчиками"   # your own searches only
  python find_links.py --dry-run             # show what would be added, write nothing
"""
import argparse
import re
from collections import Counter

from config import DATA, MIN_MINUTES, MAX_MINUTES, ytdlp_opts

UPLOAD_QUERIES = [
    "podcast full episode", "comedy podcast full episode", "interview podcast full",
    "talk show full episode", "gaming podcast", "tech podcast interview",
    "подкаст полный выпуск", "подкаст интервью", "юмористический подкаст", "разговорное шоу",
    "интервью полная версия", "стендап шоу полный выпуск",
    "o'zbekcha podkast", "podkast suhbat", "intervyu to'liq", "ochiq suhbat",
]
STREAM_QUERIES = [
    "just chatting stream vod", "full stream vod", "gaming livestream full", "podcast live stream full",
    "live q&a stream", "irl stream vod",
    "стрим запись полностью", "стрим общение", "стрим полный", "стрим с подписчиками",
    "jonli efir to'liq", "stream o'zbek tilida",
]
BAD_TITLE = re.compile(r"highlight|best moments|compilation|#shorts|\bshorts\b|top \d+|нарезк|лучшие моменты|"
                       r"подборк|eng yaxshi lahzalar|trailer|трейлер|music mix|asmr|sleep", re.IGNORECASE)


def search(query, n):
    """YouTube search through yt-dlp. Returns light-weight entries (no video download)."""
    import yt_dlp
    with yt_dlp.YoutubeDL(ytdlp_opts(extract_flat=True, quiet=True, no_warnings=True)) as ydl:
        info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    return info.get("entries") or []


def suitable(e, min_views):
    minutes = (e.get("duration") or 0) / 60
    return (e.get("id") and MIN_MINUTES <= minutes <= MAX_MINUTES
            and (e.get("view_count") or 0) >= min_views
            and not BAD_TITLE.search(e.get("title") or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=200, help="how many new links to add")
    ap.add_argument("--per-query", type=int, default=60, help="search results checked per query")
    ap.add_argument("--min-views", type=int, default=100_000)
    ap.add_argument("--max-per-channel", type=int, default=5)
    ap.add_argument("--query", action="append", help="your own search (can repeat); replaces the built-in list")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    urls_file = DATA / "urls.txt"
    existing = set()
    if urls_file.exists():
        existing = {m.group(1) for line in open(urls_file, encoding="utf-8")
                    for m in [re.search(r"v=([\w-]{11})", line)] if m}
    queries = [(q, None) for q in args.query] if args.query else \
              [(q, "upload") for q in UPLOAD_QUERIES] + [(q, "stream") for q in STREAM_QUERIES]

    pools = {"stream": [], "upload": []}
    seen, per_channel = set(existing), Counter()
    for i, (q, kind) in enumerate(queries, 1):
        try:
            entries = search(q, args.per_query)
        except Exception as e:
            print(f"[{i}/{len(queries)}] '{q}': search failed ({e})")
            continue
        kept = 0
        for e in entries:
            vid, ch = e.get("id"), e.get("channel_id") or e.get("channel") or e.get("id")
            if vid in seen or per_channel[ch] >= args.max_per_channel or not suitable(e, args.min_views):
                continue
            was_live = e.get("live_status") == "was_live"
            pool = "stream" if was_live else "upload"      # chat replay only exists for past livestreams
            pools[pool].append(dict(id=vid, title=e.get("title") or "", minutes=e["duration"] / 60,
                                    views=e.get("view_count") or 0, query=q))
            seen.add(vid)
            per_channel[ch] += 1
            kept += 1
        print(f"[{i}/{len(queries)}] '{q}': {len(entries)} results, {kept} kept")

    # take about half livestreams, half uploads (if one pool is short, fill from the other)
    half = args.target // 2
    take_s = min(len(pools["stream"]), half)
    take_u = min(len(pools["upload"]), args.target - take_s)
    take_s = min(len(pools["stream"]), args.target - take_u)
    chosen = pools["stream"][:take_s] + pools["upload"][:take_u]

    print(f"\nfound {len(pools['stream'])} past livestreams and {len(pools['upload'])} normal uploads; "
          f"adding {take_s} + {take_u} = {len(chosen)} new links")
    if args.dry_run:
        for c in chosen[:20]:
            print(f"  {c['minutes']:5.1f} min {c['views']:>11,} views  {c['title'][:60]}")
        print("  ... (dry run, nothing written)")
        return
    with open(urls_file, "a", encoding="utf-8") as f:
        f.write("\n# ---- added by find_links.py ----\n")
        for c in chosen:
            f.write(f"https://www.youtube.com/watch?v={c['id']}\n")
    print(f"written to {urls_file}. Next: python collect.py --meta-only")


if __name__ == "__main__":
    main()
