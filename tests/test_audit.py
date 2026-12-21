import json
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from steam_absa.audit import NearDuplicates, read_jsonl, word_shingles
from steam_absa.collect import json_bytes, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


class AuditTests(unittest.TestCase):
    def test_long_near_duplicates_detected_and_exact_matches_skipped(self):
        index = NearDuplicates()
        original = " ".join(f"word{number}" for number in range(80))
        changed = original.replace("word30", "changed")
        self.assertIsNone(index.add("1", original, word_shingles(original)))
        self.assertIsNone(index.add("2", original, word_shingles(original)))
        match = index.add("3", changed, word_shingles(changed))
        self.assertEqual(match["related_review_id"], "1")
        self.assertGreaterEqual(match["jaccard"], 0.85)
        self.assertIsNone(index.add("4", "good game", word_shingles("good game")))

    def test_cli_writes_audit_without_changing_corpus(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_text(CONFIG.read_text().replace("../data", "data").replace("../results", "results"))
            data = root / "data"
            raw_relative = "raw/corpora/test/reviews/101/000001.json"
            raw_page = data / raw_relative
            raw_page.parent.mkdir(parents=True)
            source = data / "normalized" / "test"
            source.mkdir(parents=True)

            rows = [
                (101, "1", "   A good game", True, "english"),
                (101, "2", "a GOOD game", True, "english"),
                (101, "3", "a good game", False, "english"),
                (102, "4", "a good game", True, "english"),
                (101, "5", "\u200b", True, "english"),
                (101, "6", "texte en français", True, "french"),
                (101, "7", "приятная игра для любителей этого жанра", False, "english"),
                (101, "1", "Already reviewed", True, "english"),
                (101, "8", "Missing language", True, None),
            ]
            raw_records = [
                {
                    "recommendationid": review_id, "review": text, "voted_up": recommended, "language": language,
                    "author": {"playtime_at_review": -5 if review_id == "7" else 10, "playtime_forever": 6},
                }
                for _, review_id, text, recommended, language in rows
            ]
            normalized = [{
                "app_id": app, "review_id": review_id, "review_text": text, "recommended": recommended,
                "language": language, "playtime_at_review": None if review_id == "7" else 10,
                "playtime_forever": 6, "raw_page": raw_relative, "raw_index": position,
            } for position, (app, review_id, text, recommended, language) in enumerate(rows)]
            raw_page.write_bytes(json_bytes({"response": {"reviews": raw_records + [{"review": ""}]}}))
            reviews_path = source / "reviews.jsonl"
            write_jsonl(reviews_path, normalized)
            write_jsonl(source / "exclusions.jsonl", [{
                "raw_page": raw_relative, "raw_index": len(rows), "app_id": 101,
                "review_id": "9", "reason": "missing_review_text",
            }])
            received = len(rows) + 1
            write_jsonl(source / "review_pages.jsonl", [{
                "raw_page": raw_relative, "received": received, "sha256": sha256(raw_page.read_bytes()).hexdigest(),
            }])
            (source / "summary.json").write_bytes(json_bytes({
                "received": received, "settings": {"language": "english", "seed": 42},
                "reviews_sha256": sha256(reviews_path.read_bytes()).hexdigest(),
            }))
            originals = {path: path.read_bytes() for path in [raw_page, *source.iterdir()]}
            command = ["steam-absa", "audit", "--run-id", "test", "--config", str(config)]
            subprocess.run(command, capture_output=True, text=True, check=True)

            output = root / "results/audit/test"
            summary = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(summary["input"]["reviews"], 9)
            self.assertEqual(summary["eligible"]["reviews"], 4)
            self.assertEqual(summary["eligible"]["recommended"], 2)
            self.assertEqual(summary["eligible"]["not_recommended"], 2)
            self.assertEqual(summary["cross_game_exact_text_groups"], 1)
            self.assertEqual(summary["warnings_by_reason"]["playtime_at_review_negative"], 1)
            self.assertEqual(summary["warnings_by_reason"]["english_label_mostly_non_latin"], 1)
            self.assertEqual(summary["warnings_by_reason"]["same_text_opposite_recommendation"], 1)
            self.assertEqual(summary["excluded_by_stage"], {
                "P1-03": {"missing_review_text": 1},
                "P1-04": {
                    "duplicate_text_same_game_and_recommendation": 1, "empty_or_invalid_review_text": 1,
                    "unexpected_language": 1, "duplicate_review_id": 1, "missing_language": 1,
                },
            })
            self.assertEqual(read_jsonl(data / "audited/test/reviews.jsonl"),
                             [normalized[index] for index in (0, 2, 3, 6)])
            self.assertEqual(len(read_jsonl(output / "exclusions.jsonl")), 6)
            self.assertEqual(originals, {path: path.read_bytes() for path in originals})

            raw_page.write_bytes(raw_page.read_bytes() + b"\n")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("raw page checksum mismatch", result.stderr)
