import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from steam_absa.audit import read_jsonl
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.embed import file_hash
from steam_absa.preprocess import clean_review_text
from steam_absa.target_rules import target_spans


class TargetTests(unittest.TestCase):
    def test_explicit_and_unstated_objects(self):
        cases = (
            ("The combat system and double jump are fun.", "gameplay", ["combat system", "double jump"]),
            ("The character named “City Mouse” is well written.", "story", ["City Mouse"]),
            ("Character X has an interesting role.", "story", ["X"]),
            ("Chapter 3 dragged on.", "story", ["Chapter 3"]),
            ("The Boss Rush is too easy.", "difficulty", ["Boss Rush"]),
            ("THE BOSS AND EVERYONE ELSE FEELS OFF", "story", []),
            ("Graphics are great.", "graphics", []),
            ("It is fun, but the combat system needs work.", "music", []),
            ("Unlike the combat system, this feels polished.", "gameplay", []),
        )
        for text, aspect, expected in cases:
            with self.subTest(text=text, aspect=aspect):
                self.assertEqual([text[span.start:span.end] for span in target_spans(text, aspect)], expected)

    def test_cli_retains_each_rating_and_quotes_the_original_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_bytes(json_bytes({"app_id": 1, "language": "english", "seed": 42, "review_limit": 300,
                                           "embedding_model": "fixture", "data_dir": "data", "results_dir": "results"}))
            original = "The [b]wall jump[/b] and double\tjump feel good, but the camera is poor."
            cleaned = clean_review_text(original)
            source = root / "data/processed/sample/reviews.jsonl"
            write_jsonl(source, [{"app_id": 1, "review_id": "10", "review_text": original, "review_text_clean": cleaned}])
            predictions = root / "results/predictions/sample/experiment/segments.jsonl"
            split = original.index(",")
            second = original.index("the camera")
            write_jsonl(predictions, [{
                "app_id": 1, "review_id": "10", "segment_id": "1:10:1", "segment_number": 1, "cluster_id": 2,
                "raw_page": "raw/example.json", "raw_index": 0, "recommended": True, "document_sentiment": "positive",
                "segment_sentiment": "neutral", "split": "test", "segment_text": cleaned,
                "evidence": original, "evidence_start_char": 0, "evidence_end_char": len(original),
                "aspects": [
                    {"aspect": "gameplay", "aspect_sentiment": "positive", "evidence": original[:split],
                     "evidence_start_char": 0, "evidence_end_char": split},
                    {"aspect": "camera", "aspect_sentiment": "negative", "evidence": original[second:],
                     "evidence_start_char": second, "evidence_end_char": len(original)},
                ],
            }])
            predictions.with_name("summary.json").write_bytes(json_bytes({
                "stage": "P1-12", "run_id": "sample", "artifacts_sha256": {"segments.jsonl": file_hash(predictions)},
                "source": {"reviews_sha256": file_hash(source)}, "corpus": {"segments": 1, "aspect_ratings": 2},
            }))
            command = ["steam-absa", "extract", "--config", str(config), "--run-id", "sample", "--prediction-run", "experiment"]
            subprocess.run(command, capture_output=True, text=True, check=True)
            (path,) = (root / "results/targets/sample").glob("*/targets.jsonl")
            rows = read_jsonl(path)
            self.assertEqual([(r["aspect_index"], r["target"]) for r in rows],
                             [(1, "wall jump"), (1, "double\tjump"), (2, None)])
            self.assertEqual([r["aspect_sentiment"] for r in rows], ["positive", "positive", "negative"])
            for row in rows:
                self.assertEqual(row["evidence"], original[row["evidence_start_char"]:row["evidence_end_char"]])
                if row["target"] is not None:
                    self.assertEqual(row["target"], original[row["target_start_char"]:row["target_end_char"]])
            summary = json.loads(path.with_name("summary.json").read_bytes())
            self.assertEqual(summary["counts"], {"segments": 1, "aspect_ratings": 2, "ratings_with_target": 1,
                                                  "ratings_without_target": 1, "target_mentions": 2})
            predictions.write_bytes(predictions.read_bytes() + b"\n")
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 1)
            self.assertIn("checksum mismatch", rejected.stderr)
