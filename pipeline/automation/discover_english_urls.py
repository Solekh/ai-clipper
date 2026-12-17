"""Discover English-query YouTube candidates without editing the project URL list."""
import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path("/home/ubuntu/AI-project")
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA  # noqa: E402
from find_links import BAD_TITLE, search  # noqa: E402

ENGLISH_QUERIES = (
    "English podcast full episode interview",
    "English comedy podcast full episode",
    "English long form interview conversation",
    "English talk show full episode",
    "English gaming livestream full stream VOD",
    "English just chatting livestream VOD",
    "English tech podcast full episode",
    "English business podcast full interview",
    "English science podcast full episode",
    "English culture podcast long conversation",
)


def existing_ids(exclude_file):
    ids = set()
    urls_file = DATA / "urls.txt"
    if urls_file.exists():
        for line in urls_file.read_text(encoding="utf-8").splitlines():
            match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", line)
            if match:
                ids.add(match.group(1))
    ids.update(path.stem for path in (DATA / "meta").glob("*.json"))
    for candidate_file in Path(__file__).parent.glob("english_urls*.txt"):
        if candidate_file.resolve() == exclude_file.resolve():
            continue
        for line in candidate_file.read_text(encoding="utf-8").splitlines():
            match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", line)
            if match:
                ids.add(match.group(1))
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=150, help="candidate links to discover")
    parser.add_argument("--per-query", type=int, default=60)
    parser.add_argument("--min-views", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/clipper-automation/english_urls.txt"))
    args = parser.parse_args()
    if args.target < 1 or args.per_query < 1 or args.min_views < 0:
        parser.error("target and per-query must be positive; min-views cannot be negative")

    seen = existing_ids(args.output)
    per_channel = Counter()
    candidates = []
    for query in ENGLISH_QUERIES:
        try:
            entries = search(query, args.per_query)
        except Exception as exc:
            print(f"Search failed for {query!r}: {exc}", flush=True)
            continue
        kept = 0
        for entry in entries:
            video_id = entry.get("id")
            channel = entry.get("channel_id") or entry.get("channel") or video_id
            duration = entry.get("duration") or 0
            title = entry.get("title") or ""
            if (not video_id or video_id in seen or per_channel[channel] >= 5
                    or not 20 * 60 <= duration <= 200 * 60
                    or (entry.get("view_count") or 0) < args.min_views
                    or BAD_TITLE.search(title)):
                continue
            seen.add(video_id)
            per_channel[channel] += 1
            candidates.append({
                "id": video_id,
                "title": title,
                "minutes": duration / 60,
                "views": entry.get("view_count") or 0,
            })
            kept += 1
            if len(candidates) >= args.target:
                break
        print(f"{query}: {len(entries)} search results, {kept} candidates kept", flush=True)
        if len(candidates) >= args.target:
            break
        time.sleep(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(f"https://www.youtube.com/watch?v={item['id']}\n" for item in candidates),
        encoding="utf-8",
    )
    print(f"Wrote {len(candidates)} candidate URLs to {args.output}", flush=True)
    for item in candidates[:10]:
        print(f"{item['minutes']:5.1f} min {item['views']:>11,} views {item['title'][:70]}")
    if len(candidates) < args.target:
        print("Candidate target not reached; this list may produce fewer English eligible videos.")


if __name__ == "__main__":
    main()
