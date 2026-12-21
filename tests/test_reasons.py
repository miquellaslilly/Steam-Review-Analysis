import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from steam_absa.audit import read_jsonl
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.config import load_config
from steam_absa.embed import file_hash
from steam_absa.preprocess import clean_review_with_offsets
from steam_absa.reason_rules import reason_spans
from steam_absa.segment import sentence_spans
from steam_absa.targets import extract_targets


class ReasonTests(unittest.TestCase):
    def test_explicit_causality_and_no_guessed_explanations(self):
        cases = (
            ("The latest update ruined the performance.", ["The latest update"]),
            ("Constant FPS drops make it unplayable.", ["Constant FPS drops"]),
            ("Because buttons do not register, the controls are frustrating.", ["buttons do not register"]),
            ("I cannot recommend it because of lag.", ["lag"]),
            ("I enjoy it because the combat is responsive and because the puzzles reward planning.",
             ["the combat is responsive", "the puzzles reward planning"]),
            ("Crashes on startup.", ["Crashes on startup"]),
            ("No FPS drops.", ["No FPS drops"]),
            ("The soundtrack is wonderful.", []),
            ("The story is cliché because of that.", []),
            ("I recommend it because it's a good game.", []),
            ("I loved it when it makes sense to redo the level.", []),
            ("It was made by an indie company and has great music.", []),
            ("I played this since 2020.", []),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual([text[span.start:span.end] for span in reason_spans(text)], expected)

    def test_cli_builds_review_records_with_exact_quotes_and_preserves_every_aspect(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            config_path = base / "config.yaml"
            config_path.write_bytes(json_bytes({"app_id": 1, "language": "english", "seed": 42, "review_limit": 300,
                                                "embedding_model": "fixture", "data_dir": "data", "results_dir": "results"}))
            config = load_config(config_path)
            original = ("The latest update ruined the performance. Constant FPS drops make it unplayable. "
                        "I cannot recommend it because of the new [b]microtransactions[/b]. "
                        "The soundtrack is great. The combat system is great because attacks flow naturally "
                        "and because enemies react\tto combos.")
            clean, offsets = clean_review_with_offsets(original)
            key = {"app_id": 1, "review_id": "10", "recommended": False}
            processed = config.data_dir / "processed/sample"
            source_reviews = processed / "reviews.jsonl"
            source_segments = processed / "segments.jsonl"
            write_jsonl(source_reviews, [{**key, "review_text": original, "review_text_clean": clean}])
            review_prediction = {**key, "document_sentiment": "negative", "mixed_aspect_sentiment": True}
            segments = []
            predictions = []
            aspects = ("performance", "performance", "monetization", "music", "gameplay")
            for n, ((start, end), aspect) in enumerate(zip(sentence_spans(clean), aspects, strict=True), 1):
                segment = {**key, "segment_id": f"1:10:{n}", "segment_number": n, "start_char": start, "end_char": end,
                           "segment_text": clean[start:end], "raw_page": "raw/example.json", "raw_index": 0}
                segments.append(segment)
                left, right = offsets[start][0], offsets[end - 1][1]
                quote = {"evidence": original[left:right], "evidence_start_char": left, "evidence_end_char": right}
                tone = "negative" if n < 4 else "positive"
                predictions.append({**segment, **quote, "cluster_id": 1, "document_sentiment": "negative",
                                    "segment_sentiment": tone, "split": "test", "aspects": [
                                        {"aspect": aspect, "aspect_sentiment": tone, **quote},
                                    ]})
            write_jsonl(source_segments, segments)
            upstream = config.results_dir / "predictions/sample/fragments"
            write_jsonl(upstream / "segments.jsonl", predictions)
            write_jsonl(upstream / "reviews.jsonl", [review_prediction])
            (upstream / "summary.json").write_bytes(json_bytes({
                "stage": "P1-12", "run_id": "sample", "corpus": {"reviews": 1, "segments": 5, "aspect_ratings": 5},
                "artifacts_sha256": {name: file_hash(upstream / name) for name in ("segments.jsonl", "reviews.jsonl")},
                "source": {"reviews_sha256": file_hash(source_reviews), "segments_sha256": file_hash(source_segments)},
            }))
            target_dir, _ = extract_targets(config, run_id="sample", prediction_run="fragments")
            command = ["steam-absa", "extract-reasons", "--config", str(config_path), "--run-id", "sample",
                       "--target-run", target_dir.name]
            subprocess.run(command, capture_output=True, text=True, check=True)
            (output,) = (config.results_dir / "reasons/sample").glob("*/reviews.jsonl")
            (review,) = read_jsonl(output)
            self.assertFalse(review["recommended"])
            self.assertEqual(review["document_sentiment"], "negative")
            self.assertTrue(review["contradiction"])
            self.assertEqual([row["aspect"] for row in review["aspects"]], list(aspects))
            self.assertEqual(review["aspects"][3]["reason_status"], "not_expressed")
            self.assertEqual(review["aspects"][3]["reasons"], [])
            self.assertEqual([item["reason"] for item in review["aspects"][4]["reasons"]],
                             ["attacks flow naturally", "enemies react\tto combos"])
            self.assertEqual(review["aspects"][2]["targets"][0]["target"], "microtransactions")
            self.assertEqual(len(review["recommendation_reasons"]), 1)
            found = review["recommendation_reasons"] + [item for row in review["aspects"] for item in row["reasons"]]
            self.assertEqual(len(found), 6)
            for item in found:
                self.assertTrue(item["reason"] and item["evidence"])
                self.assertEqual(item["evidence"], original[item["evidence_start_char"]:item["evidence_end_char"]])
                self.assertEqual(item["reason"], original[item["reason_start_char"]:item["reason_end_char"]])
