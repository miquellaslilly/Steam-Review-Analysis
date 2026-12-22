import csv
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from steam_absa.artifacts import file_hash, json_bytes, read_jsonl, write_jsonl
from steam_absa.config import DEFAULT_PLAYTIME_BOUNDARIES_HOURS, load_config


@unittest.skipUnless(find_spec("matplotlib"), "sentiment extra is required")
class PlaytimeTests(unittest.TestCase):
    def test_intervals_cover_exact_boundaries(self):
        from steam_absa.playtime import time_group

        boundaries = DEFAULT_PLAYTIME_BOUNDARIES_HOURS
        minutes = (0, 119, 120, 599, 600, 2999, 3000, 5999, 6000, 6001)
        self.assertEqual([time_group(value, boundaries) for value in minutes], [0, 0, 1, 1, 2, 2, 3, 3, 3, 4])

    def test_cli_retains_missing_playtime_and_deduplicates_aspect_reason_spans(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = {"app_id": 1, "language": "english", "seed": 42, "review_limit": 40,
                        "embedding_model": "fixture", "data_dir": "data", "results_dir": "results",
                        "playtime_boundaries_hours": [1, 2]}
            config_path = root / "config.yaml"
            config_path.write_bytes(json_bytes(settings))
            self.assertEqual(load_config(config_path).playtime_boundaries_hours, (1, 2))
            source = root / "data/processed/sample/reviews.jsonl"
            originals = [{"app_id": 1, "review_id": str(index), "playtime_at_review": minutes,
                          "playtime_forever": 8000, "recommended": False, "review_text": "Controls are clunky."}
                         for index, minutes in enumerate((119, 120, 121, None), start=1)]
            write_jsonl(source, originals)
            source_hash = file_hash(source)
            upstream = root / "results/reasons/sample/input"
            quote = {"segment_id": "1:1:1", "reason": "Controls are clunky",
                     "reason_start_char": 0, "reason_end_char": 19, "evidence": "Controls are clunky.",
                     "evidence_start_char": 0, "evidence_end_char": 20, "reason_method": "stated_detail"}
            negative = {"aspect": "controls", "aspect_sentiment": "negative", "reasons": [quote]}
            p1 = [{**row, "document_sentiment": "negative", "aspects": [negative, negative] if index == 0 else [],
                   "recommendation_reasons": []} for index, row in enumerate(originals)]
            write_jsonl(upstream / "reviews.jsonl", p1)
            (upstream / "summary.json").write_bytes(json_bytes({
                "stage": "P1-15", "run_id": "sample", "app_id": None, "reviews_output_sha256": file_hash(upstream / "reviews.jsonl"),
                "source": {"reviews_sha256": source_hash}, "counts": {"reviews": 4}, "versions": {},
            }))
            p2 = root / "result/p2-02/sample/info"
            predictions = p2 / "predictions.jsonl"
            write_jsonl(predictions, [{"app_id": row["app_id"], "review_id": row["review_id"],
                                       "informativeness": "low"} for row in originals])
            (p2 / "summary.json").write_bytes(json_bytes({
                "stage": "P2-02", "run_id": "sample", "app_id": None, "source": {"processed_reviews_sha256": source_hash},
                "artifacts_sha256": {"predictions.jsonl": file_hash(predictions)}, "selected_model": "fixture",
            }))
            subprocess.run(["steam-absa", "analyze-playtime", "--config", str(config_path), "--run-id", "sample",
                            "--reason-run", "input", "--informativeness-run", "info"],
                           capture_output=True, text=True, check=True)
            (output,) = (root / "result/p2-05/sample").iterdir()
            grouped = read_jsonl(output / "review_groups.jsonl")
            self.assertEqual([row["group"] for row in grouped], ["[1, 2]", "[1, 2]", ">2", "Время неизвестно"])
            self.assertIsNone(grouped[-1]["playtime_at_review"])
            self.assertEqual(grouped[-1]["time_issue"], "missing_playtime_at_review")
            (reason,) = read_jsonl(output / "reasons.jsonl")
            self.assertEqual(reason["evidence"], quote["evidence"])
            with (output / "aspects.csv").open(encoding="utf-8-sig", newline="") as stream:
                row = next(item for item in csv.DictReader(stream) if item["group"] == "[1, 2]")
            self.assertEqual((row["reviews_negative"], row["ratings_negative"]), ("1", "2"))
            self.assertEqual(file_hash(source), source_hash)
