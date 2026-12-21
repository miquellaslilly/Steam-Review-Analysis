import json
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from steam_absa.audit import read_jsonl
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.segment import sentence_spans


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


class SegmentTests(unittest.TestCase):
    def test_sentences_preserve_text_offsets_and_protect_internal_punctuation(self):
        text = (
            '  Dr. J. Bell says version 2.0.1 is great. E.g. the Dash Crystal works! '
            '"Really?!" See https://example.test/guide?q=jump&v=2.0. Next comes the boss... '
            'at 3 p.m. sharp. 末尾很好。真的嗎？ Hidden ending  '
        )
        expected = [
            "Dr. J. Bell says version 2.0.1 is great.",
            "E.g. the Dash Crystal works!",
            '"Really?!"',
            "See https://example.test/guide?q=jump&v=2.0.",
            "Next comes the boss... at 3 p.m. sharp.",
            "末尾很好。",
            "真的嗎？",
            "Hidden ending",
        ]
        spans = list(sentence_spans(text))
        self.assertEqual([text[start:end] for start, end in spans], expected)
        self.assertEqual(spans[0][0], 2)
        self.assertEqual(list(sentence_spans(" \n\t ")), [])

    def test_cli_writes_numbered_segments_and_logs_empty_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_text(CONFIG.read_text().replace("../data", "data").replace("../results", "results"))
            processed = root / "data/processed/test"
            source = processed / "reviews.jsonl"
            rows = [
                {
                    "app_id": game, "review_id": review, "review_text_clean": text,
                    "raw_page": "raw/example.json", "raw_index": position,
                }
                for position, (game, review, text) in enumerate([
                    (101, "7", "Great game. Tough boss!"),
                    (102, "7", "No final punctuation"),
                    (102, "8", ""),
                ])
            ]
            write_jsonl(source, rows)
            original = source.read_bytes()
            summary = root / "results/preprocess/test/summary.json"
            summary.parent.mkdir(parents=True)
            summary.write_bytes(json_bytes({
                "processed_sha256": sha256(original).hexdigest(),
                "reviews": len(rows),
            }))
            command = ["steam-absa", "segment", "--run-id", "test", "--config", str(config)]
            subprocess.run(command, capture_output=True, text=True, check=True)

            output = processed / "segments.jsonl"
            segments = read_jsonl(output)
            self.assertEqual(
                [(row["segment_id"], row["segment_number"], row["segment_text"]) for row in segments],
                [("101:7:1", 1, "Great game."), ("101:7:2", 2, "Tough boss!"),
                 ("102:7:1", 1, "No final punctuation")],
            )
            for segment in segments:
                review = rows[segment["raw_index"]]
                self.assertEqual(
                    (segment["app_id"], segment["review_id"], segment["raw_page"]),
                    (review["app_id"], review["review_id"], review["raw_page"]),
                )
                self.assertEqual(segment["segment_text"],
                                 review["review_text_clean"][segment["start_char"]:segment["end_char"]])
            self.assertEqual(source.read_bytes(), original)
            report = root / "results/segment/test"
            results = json.loads((report / "summary.json").read_bytes())
            self.assertEqual(results["reviews_with_segments"], 2)
            self.assertEqual(results["segments"], 3)
            self.assertEqual(results["segments_sha256"], sha256(output.read_bytes()).hexdigest())
            self.assertEqual(read_jsonl(report / "warnings.jsonl"), [{
                "app_id": 102, "review_id": "8", "raw_page": "raw/example.json",
                "raw_index": 2, "issue": "empty_cleaned_text",
            }])
