"""Download, label, featurize, and archive videos in resumable batches.

The existing yt-dlp cookie configuration is used by collect.py. AWS credentials
are read from the normal AWS CLI credential chain and are never stored here.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(os.environ.get("CLIPPER_PROJECT_DIR", "/home/ubuntu/AI-project")).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AUDIO_DIR, DATA, FEATURE_DIR, LABEL_DIR, META_DIR, RAW_DIR, TRANSCRIPT_DIR

ROOT = PROJECT_ROOT
DEFAULT_S3_PREFIX = "s3://projectaidataset/ai-clipper/datasets/v1/data/"
RETRY_STATUSES = {"error", "error_download"}


def read_urls(path):
    seen = set()
    urls = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            url = line.strip()
            if not url or url.startswith("#") or url in seen:
                continue
            seen.add(url)
            urls.append(url)
    return urls


def video_id_from_url(url):
    parsed = urlparse(url)
    if parsed.hostname and parsed.hostname.endswith("youtu.be"):
        video_id = parsed.path.strip("/").split("/", 1)[0]
        return video_id if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) else None
    query_id = parse_qs(parsed.query).get("v", [None])[0]
    if query_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", query_id):
        return query_id
    match = re.search(r"/(?:shorts|embed)/([A-Za-z0-9_-]{11})(?:/|$)", parsed.path)
    return match.group(1) if match else None


def collection_rows():
    path = DATA / "collection_log.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def eligible_download_count(min_minutes, max_minutes):
    count = 0
    for path in META_DIR.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read metadata file {path}: {exc}") from exc
        duration = meta.get("duration") or 0
        if (meta.get("heatmap") and min_minutes * 60 <= duration <= max_minutes * 60
                and (RAW_DIR / f"{path.stem}.mp4").exists()):
            count += 1
    return count


def eligible_feature_count(min_minutes, max_minutes):
    count = 0
    for path in META_DIR.glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read metadata file {path}: {exc}") from exc
        duration = meta.get("duration") or 0
        video_id = path.stem
        if (meta.get("heatmap") and min_minutes * 60 <= duration <= max_minutes * 60
                and (RAW_DIR / f"{video_id}.mp4").exists()
                and (LABEL_DIR / f"{video_id}.csv").exists()
                and (FEATURE_DIR / f"{video_id}.csv").exists()):
            count += 1
    return count


def load_state(state_path, urls, args):
    settings = {
        "batch_size": args.batch_size,
        "target_videos": args.target_videos,
        "min_minutes": args.min_minutes,
        "max_minutes": args.max_minutes,
        "whisper_model": args.whisper_model,
        "s3_prefix": args.s3_prefix,
        "english_only": args.english_only,
    }
    if not state_path.exists():
        return {"settings": settings, "completed_urls": [], "completed_batches": 0}
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read preparation checkpoint {state_path}: {exc}") from exc
    if state.get("settings") != settings:
        raise RuntimeError("Preparation settings differ from checkpoint; resume with the original settings.")
    if not set(state.get("completed_urls", [])).issubset(set(urls)):
        raise RuntimeError("The URL list removed previously completed entries; restore them before resuming.")
    return state


def state_s3_key(state_path):
    if state_path.resolve() == (DATA / "preparation_state.json").resolve():
        return "preparation_state.json"
    return f"batch_reports/{state_path.name}"


def save_state(state_path, state, urls):
    state["url_list_sha256"] = hashlib.sha256("\n".join(urls).encode("utf-8")).hexdigest()
    temporary_path = state_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary_path.replace(state_path)


def run_logged(command, log_file):
    print("$ " + " ".join(str(part) for part in command), flush=True)
    log_file.write("$ " + " ".join(str(part) for part in command) + "\n")
    log_file.flush()
    output = []
    with subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    ) as process:
        if process.stdout is not None:
            for line in process.stdout:
                print(line, end="", flush=True)
                log_file.write(line)
                log_file.flush()
                output.append(line)
        status = process.wait()
    if status:
        raise RuntimeError(f"Command exited with status {status}: {command[0]}")
    return "".join(output)


def sync_to_s3(prefix, log_file):
    command = [
        "aws", "s3", "sync", str(DATA) + "/", prefix,
        "--exclude", "*",
        "--include", "meta/*",
        "--include", "labels/*",
        "--include", "features/*",
        "--include", "raw/*",
        "--include", "transcripts/*",
        "--include", "split.csv",
        "--include", "urls.txt",
        "--include", "collection_log.csv",
        "--include", "preparation_failures.csv",
        "--include", "preparation_state.json",
        "--include", "language_screen.csv",
        "--include", "batch_reports/*",
        "--only-show-errors",
    ]
    run_logged(command, log_file)


def feature_failures(output):
    failures = []
    current_video = ""
    for line in output.splitlines():
        match = re.search(r"\[\d+/\d+\]\s+([A-Za-z0-9_-]+)", line)
        if match:
            current_video = match.group(1)
        if "FAILED:" in line:
            failures.append({"video_id": current_video, "error": line.split("FAILED:", 1)[1].strip()})
    return failures


def collection_error_messages(output, urls):
    errors = {}
    for line in output.splitlines():
        if "ERROR " in line:
            for url in urls:
                if url in line:
                    errors[url] = line.split(url, 1)[1].lstrip(": ").strip()
                    break
        elif "download failed for " in line:
            for url in urls:
                if url in line:
                    errors[url] = line.split(url, 1)[1].lstrip(": ").strip()
                    break
    return errors


def append_failures(batch_number, failures):
    if not failures:
        return
    path = DATA / "preparation_failures.csv"
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=["batch", "video_id", "url", "stage", "status", "error"])
        if new_file:
            writer.writeheader()
        for item in failures:
            writer.writerow({"batch": batch_number, **item})


def classify_sample_languages(sample_languages):
    explicit_non_english = any(lang in {"ru", "uz"} for lang in sample_languages)
    if sample_languages.count("en") >= 2 and not explicit_non_english:
        return "en"
    return next(
        (lang for lang in sample_languages if lang in {"ru", "uz"}),
        "mixed_or_non_english",
    )


def screen_english(video_ids, batch_number, args, log_file):
    """Detect speech language before spending time extracting visual features."""
    import soundfile as sf

    from features import extract_audio, probe
    from faster_whisper import WhisperModel

    screen_path = DATA / "language_screen.csv"
    records = {}
    if screen_path.exists():
        with screen_path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                records[row["video_id"]] = row

    model = None
    accepted = []
    counts = Counter()
    for video_id in video_ids:
        meta_path = META_DIR / f"{video_id}.json"
        video_path = RAW_DIR / f"{video_id}.mp4"
        labels_path = LABEL_DIR / f"{video_id}.csv"
        if not (meta_path.exists() and video_path.exists() and labels_path.exists()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        duration = meta.get("duration") or 0
        if not meta.get("heatmap") or not (args.min_minutes * 60 <= duration <= args.max_minutes * 60):
            continue

        transcript_path = TRANSCRIPT_DIR / f"{video_id}.json"
        wav_path = AUDIO_DIR / f"{video_id}.wav"
        try:
            if transcript_path.exists():
                transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
                language = transcript.get("language", "unknown")
                sample_languages = [language]
            else:
                _, _, _, has_audio = probe(video_path)
                if not has_audio:
                    counts["no_audio"] += 1
                    records[video_id] = {
                        "video_id": video_id, "language": "unknown", "sample_languages": "",
                        "accepted_english": "false", "reason": "no_audio", "batch": str(batch_number),
                    }
                    continue
                extract_audio(video_path, wav_path)
                if model is None:
                    model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")

                with sf.SoundFile(wav_path) as audio:
                    sample_rate = audio.samplerate
                    sample_frames = 30 * sample_rate
                    sample_languages = []
                    for fraction in (0.1, 0.5, 0.9):
                        start_frame = max(0, min(
                            audio.frames - sample_frames,
                            int(audio.frames * fraction - sample_frames / 2),
                        ))
                        audio.seek(start_frame)
                        sample = audio.read(sample_frames, dtype="float32", always_2d=False)
                        if len(sample) < sample_rate * 5:
                            sample_languages.append("unknown")
                            continue
                        segments, info = model.transcribe(sample, beam_size=1, vad_filter=True)
                        detected_text = " ".join(segment.text.strip() for segment in segments).strip()
                        sample_languages.append(info.language if detected_text else "unknown")

                language = classify_sample_languages(sample_languages)
                if language == "en":
                    segments, info = model.transcribe(
                        str(wav_path), word_timestamps=True, vad_filter=True, language="en"
                    )
                    transcript = {
                        "language": info.language,
                        "segments": [
                            {
                                "start": segment.start,
                                "end": segment.end,
                                "text": segment.text.strip(),
                                "words": [
                                    {"start": word.start, "end": word.end, "word": word.word}
                                    for word in (segment.words or [])
                                ],
                            }
                            for segment in segments
                        ],
                    }
                    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            counts["screen_error"] += 1
            records[video_id] = {
                "video_id": video_id, "language": "unknown", "sample_languages": "",
                "accepted_english": "false", "reason": f"screen_error: {exc}",
                "batch": str(batch_number),
            }
            log_file.write(f"English screen failed for {video_id}: {exc}\n")
            log_file.flush()
            print(f"Language screen failed for {video_id}: {exc}", flush=True)
            continue

        is_english = language == "en"
        counts["english" if is_english else "excluded_non_english"] += 1
        records[video_id] = {
            "video_id": video_id,
            "language": language,
            "sample_languages": ",".join(sample_languages),
            "accepted_english": str(is_english).lower(),
            "reason": "accepted" if is_english else "not_english",
            "batch": str(batch_number),
        }
        if is_english:
            accepted.append(video_id)
        print(
            f"Language screen {video_id}: {language} "
            f"({','.join(sample_languages)}); {'keep' if is_english else 'exclude'}",
            flush=True,
        )

    with screen_path.open("w", newline="", encoding="utf-8") as target:
        fields = ["video_id", "language", "sample_languages", "accepted_english", "reason", "batch"]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records[key] for key in sorted(records))
    return accepted, counts


def run_batch(batch_number, urls, args):
    started_at = datetime.now(timezone.utc).isoformat()
    reports_dir = DATA / "batch_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"batch_{batch_number:04d}.json"
    log_path = reports_dir / f"batch_{batch_number:04d}.log"
    statuses = {}
    collection_errors = {}
    collect_urls = []
    for url in urls:
        video_id = video_id_from_url(url)
        video_path = RAW_DIR / f"{video_id}.mp4" if video_id else None
        if video_path is not None and video_path.is_file() and video_path.stat().st_size > 0:
            statuses[url] = {"url": url, "status": "already_downloaded"}
        else:
            collect_urls.append(url)
    with log_path.open("w", encoding="utf-8") as log_file:
        if collect_urls:
            with tempfile.TemporaryDirectory(prefix="clipper-urls-") as temp_dir:
                url_file = Path(temp_dir) / "urls.txt"
                url_file.write_text("\n".join(collect_urls) + "\n", encoding="utf-8")
                for attempt in range(args.retries + 1):
                    before = len(collection_rows())
                    collect_output = run_logged(
                        [sys.executable, "collect.py", "--urls", str(url_file),
                         "--min-minutes", str(args.min_minutes),
                         "--max-minutes", str(args.max_minutes)],
                        log_file,
                    )
                    collection_errors.update(collection_error_messages(collect_output, collect_urls))
                    added = collection_rows()[before:]
                    for row in added:
                        statuses[row.get("url", "")] = row
                    failed_urls = [url for url, row in statuses.items()
                                   if row.get("status") in RETRY_STATUSES]
                    if attempt >= args.retries or not failed_urls:
                        break
                    print(
                        f"Retrying {len(failed_urls)} transient collection errors "
                        f"(attempt {attempt + 1}/{args.retries})...",
                        flush=True,
                    )
                    time.sleep(args.retry_delay)
                    url_file.write_text("\n".join(failed_urls) + "\n", encoding="utf-8")

        run_logged([sys.executable, "labels.py"], log_file)
        video_ids = sorted({
            video_id_from_url(url) for url in urls if video_id_from_url(url)
        })
        accepted_ids = video_ids
        language_counts = {}
        if args.english_only:
            accepted_ids, counts = screen_english(video_ids, batch_number, args, log_file)
            language_counts = dict(counts)
        sync_to_s3(args.s3_prefix, log_file)
        feature_outputs = []
        if args.english_only:
            for video_id in accepted_ids:
                feature_outputs.append(run_logged(
                    [sys.executable, "build_dataset.py", "--whisper-model", args.whisper_model,
                     "--only", video_id],
                    log_file,
                ))
        else:
            feature_outputs.append(run_logged(
                [sys.executable, "build_dataset.py", "--whisper-model", args.whisper_model],
                log_file,
            ))
        features_output = "\n".join(feature_outputs)
        remaining_feature_failures = {
            item["video_id"]: item for item in feature_failures(features_output)
            if item["video_id"]
        }
        for _ in range(args.feature_retries):
            if not remaining_feature_failures:
                break
            previous_failures = dict(remaining_feature_failures)
            for video_id in previous_failures:
                retry_output = run_logged(
                    [sys.executable, "build_dataset.py", "--whisper-model", args.whisper_model,
                     "--only", video_id],
                    log_file,
                )
                retry_items = feature_failures(retry_output)
                if retry_items:
                    remaining_feature_failures[video_id] = retry_items[-1]
                else:
                    remaining_feature_failures.pop(video_id, None)

        collection_counts = Counter(row.get("status", "unknown") for row in statuses.values())
        collect_failures = [
            {"video_id": "", "url": url, "stage": "collection",
             "status": row.get("status", ""), "error": collection_errors.get(url, "")}
            for url, row in statuses.items() if row.get("status") in RETRY_STATUSES
        ]
        featurization_failures = [
            {"video_id": item["video_id"], "url": "", "stage": "features",
             "status": "failed", "error": item["error"]}
            for item in remaining_feature_failures.values()
        ]
        append_failures(batch_number, collect_failures + featurization_failures)
        report = {
            "batch": batch_number,
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_urls": len(urls),
            "reused_local_videos": len(urls) - len(collect_urls),
            "collection_statuses": dict(collection_counts),
            "language_screen": language_counts,
            "english_accepted_videos": accepted_ids if args.english_only else [],
            "feature_failures": featurization_failures,
            "eligible_downloads_total": eligible_download_count(args.min_minutes, args.max_minutes),
            "feature_files_total": sum(1 for _ in FEATURE_DIR.glob("*.csv")),
            "remaining_disk_gib": round(shutil.disk_usage(DATA).free / (1024 ** 3), 2),
            "s3_prefix": args.s3_prefix,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        sync_to_s3(args.s3_prefix, log_file)

    print(
        f"Batch {batch_number}: {len(urls)} URLs; "
        f"statuses={dict(collection_counts)}; "
        f"feature failures={len(featurization_failures)}; "
        f"eligible downloaded total={report['eligible_downloads_total']}; "
        f"features total={report['feature_files_total']}; "
        f"free disk={report['remaining_disk_gib']} GiB",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Prepare video training data and sync each batch to S3.")
    parser.add_argument("--urls", type=Path, default=DATA / "urls.txt")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--target-videos", type=int, default=500)
    parser.add_argument("--min-minutes", type=float, default=20)
    parser.add_argument("--max-minutes", type=float, default=200)
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--feature-retries", type=int, default=1)
    parser.add_argument("--retry-delay", type=int, default=30)
    parser.add_argument("--state-file", type=Path, default=DATA / "preparation_state.json")
    parser.add_argument("--english-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.target_videos < 1 or args.retries < 0
            or args.feature_retries < 0 or args.retry_delay < 0):
        parser.error("batch size and target must be positive; retries and delay cannot be negative")
    if args.min_minutes < 0 or args.max_minutes < args.min_minutes:
        parser.error("duration limits must be non-negative and max must be >= min")
    if not args.s3_prefix.startswith("s3://"):
        parser.error("--s3-prefix must be an s3:// URI")

    urls = read_urls(args.urls)
    existing = eligible_download_count(args.min_minutes, args.max_minutes)
    state_path = args.state_file
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path, urls, args)
    completed_urls = set(state.get("completed_urls", []))
    pending_urls = [url for url in urls if url not in completed_urls]
    batch_count = (len(pending_urls) + args.batch_size - 1) // args.batch_size
    print(f"Unique URLs: {len(urls)}; checkpointed: {len(completed_urls)}; "
          f"pending: {len(pending_urls)}; eligible downloads: {existing}; "
          f"target: {args.target_videos}; batches: {batch_count}; S3: {args.s3_prefix}")
    if args.dry_run:
        return
    if not urls:
        raise RuntimeError(f"No URLs found in {args.urls}")
    if state_path.resolve() != (DATA / "preparation_state.json").resolve():
        subprocess.run(
            ["aws", "s3", "cp", str(args.urls),
             args.s3_prefix.rstrip("/") + "/batch_reports/english_candidate_urls.txt",
             "--only-show-errors"],
            cwd=ROOT, check=True,
        )

    first_batch_number = int(state.get("completed_batches", 0)) + 1
    for offset in range(0, len(pending_urls), args.batch_size):
        if eligible_feature_count(args.min_minutes, args.max_minutes) >= args.target_videos:
            print(f"Target of {args.target_videos} fully prepared videos reached.")
            break
        batch_number = first_batch_number + offset // args.batch_size
        batch = pending_urls[offset:offset + args.batch_size]
        run_batch(batch_number, batch, args)
        completed_urls.update(batch)
        state["completed_urls"] = sorted(completed_urls)
        state["completed_batches"] = batch_number
        save_state(state_path, state, urls)
        subprocess.run(
            ["aws", "s3", "cp", str(state_path),
             args.s3_prefix.rstrip("/") + "/" + state_s3_key(state_path), "--only-show-errors"],
            cwd=ROOT, check=True,
        )
    print(
        f"Finished URL list. Fully prepared eligible videos: "
        f"{eligible_feature_count(args.min_minutes, args.max_minutes)} / {args.target_videos}.",
        flush=True,
    )
    save_state(state_path, state, urls)
    subprocess.run(
        ["aws", "s3", "cp", str(state_path),
         args.s3_prefix.rstrip("/") + "/" + state_s3_key(state_path), "--only-show-errors"],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
