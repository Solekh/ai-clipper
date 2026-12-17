import json
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_s3_dataset as prepare


class PrepareS3DatasetTests(unittest.TestCase):
    def test_read_urls_ignores_comments_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "urls.txt"
            path.write_text("# comment\nhttps://example.test/a\n\nhttps://example.test/a\n", encoding="utf-8")
            self.assertEqual(prepare.read_urls(path), ["https://example.test/a"])

    def test_video_id_from_supported_youtube_urls(self):
        self.assertEqual(
            prepare.video_id_from_url("https://www.youtube.com/watch?v=abcdefghijk&t=2"),
            "abcdefghijk",
        )
        self.assertEqual(prepare.video_id_from_url("https://youtu.be/abcdefghijk"), "abcdefghijk")
        self.assertEqual(
            prepare.video_id_from_url("https://www.youtube.com/shorts/abcdefghijk"),
            "abcdefghijk",
        )

    def test_english_screen_rejects_russian_or_uzbek_sample(self):
        self.assertEqual(prepare.classify_sample_languages(["en", "en", "ru"]), "ru")
        self.assertEqual(prepare.classify_sample_languages(["en", "uz", "en"]), "uz")

    def test_english_screen_requires_english_majority(self):
        self.assertEqual(prepare.classify_sample_languages(["en", "en", "unknown"]), "en")
        self.assertEqual(
            prepare.classify_sample_languages(["en", "ru", "unknown"]),
            "ru",
        )
        self.assertEqual(
            prepare.classify_sample_languages(["en", "fr", "unknown"]),
            "mixed_or_non_english",
        )

    def test_feature_failures_associate_error_with_video(self):
        failures = prepare.feature_failures(
            "[1/2] video_123456\n   FAILED: corrupt input\n[2/2] video_abcdef\n"
        )
        self.assertEqual(failures, [{"video_id": "video_123456", "error": "corrupt input"}])

    def test_collection_errors_capture_url_and_reason(self):
        url = "https://www.youtube.com/watch?v=abcdefghijk"
        output = f"[1/1] ERROR {url}: blocked\n   download failed for {url}: timeout\n"
        self.assertEqual(
            prepare.collection_error_messages(output, [url]),
            {url: "timeout"},
        )

    def test_eligible_download_count_requires_heatmap_duration_and_video(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            meta_dir, raw_dir = root / "meta", root / "raw"
            meta_dir.mkdir()
            raw_dir.mkdir()
            (meta_dir / "eligible.json").write_text(
                json.dumps({"duration": 1200, "heatmap": [{"value": 0.5}]}), encoding="utf-8"
            )
            (raw_dir / "eligible.mp4").touch()
            (meta_dir / "too_short.json").write_text(
                json.dumps({"duration": 1199, "heatmap": [{"value": 0.5}]}), encoding="utf-8"
            )
            (raw_dir / "too_short.mp4").touch()
            with patch.object(prepare, "META_DIR", meta_dir), patch.object(prepare, "RAW_DIR", raw_dir):
                self.assertEqual(prepare.eligible_download_count(20, 200), 1)

    def test_checkpoint_resumes_completed_urls(self):
        args = Namespace(
            batch_size=50,
            target_videos=500,
            min_minutes=20,
            max_minutes=200,
            whisper_model="small",
            s3_prefix="s3://bucket/prefix/",
            english_only=False,
        )
        urls = ["https://example.test/one", "https://example.test/two"]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "state.json"
            state = prepare.load_state(path, urls, args)
            state["completed_urls"] = [urls[0]]
            state["completed_batches"] = 1
            prepare.save_state(path, state, urls)
            resumed = prepare.load_state(path, urls, args)
            self.assertEqual(resumed["completed_urls"], [urls[0]])
            self.assertEqual(resumed["completed_batches"], 1)


if __name__ == "__main__":
    unittest.main()
