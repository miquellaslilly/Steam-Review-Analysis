import json
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from steam_absa.artifacts import file_hash, json_bytes, read_jsonl, write_jsonl


@unittest.skipUnless(find_spec("openpyxl"), "sentiment extra is required")
class InformativenessAnnotationTests(unittest.TestCase):
    def test_cli_imports_only_checked_labels_and_rejects_an_invalid_confirmed_value(self):
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_bytes(json_bytes({"app_id": 1, "language": "english", "seed": 42, "review_limit": 300,
                                           "embedding_model": "fixture", "data_dir": "data", "results_dir": "results"}))
            sample = root / "data/annotations/sample"
            write_jsonl(sample / "sample_reviews.jsonl", [
                {"app_id": 1, "review_id": "10"}, {"app_id": 2, "review_id": "20"}, {"app_id": 3, "review_id": "30"},
            ])
            (sample / "sample_summary.json").write_bytes(json_bytes({
                "stage": "P1-07", "run_id": "sample", "reviews": 3, "input_sha256": "fixture", "seed": 42,
            }))
            workbook_path = root / "annotations.xlsx"
            workbook = Workbook()
            self.addCleanup(workbook.close)
            sheet = workbook.active
            sheet.title = "Отзывы"
            sheet.append(("Разметка",))
            sheet.append(("review_id", "spam_or_irrelevant", "app_id", "checked", "informativeness"))
            sheet.append(("10", " no ", 1, "Yes", "HIGH"))
            sheet.append(("20", "draft", 2, "no", "draft"))
            workbook.save(workbook_path)
            command = ["steam-absa", "import-annotations", "--config", str(config), "--run-id", "sample",
                       "--annotations", str(workbook_path)]
            subprocess.run(command, capture_output=True, text=True, check=True)

            (labels,) = (sample / "p2-01").glob("*/review_labels.jsonl")
            self.assertEqual(read_jsonl(labels), [{"app_id": 1, "review_id": "10", "checked": "yes",
                                                  "informativeness": "high", "spam_or_irrelevant": "no"}])
            self.assertEqual(read_jsonl(labels.with_name("exclusions.jsonl")), [
                {"app_id": 2, "review_id": "20", "reason": "not_checked"},
                {"app_id": 3, "review_id": "30", "reason": "missing_annotation"},
            ])
            summary_path = labels.with_name("summary.json")
            summary = json.loads(summary_path.read_bytes())
            self.assertEqual(summary["status"], "awaiting_review")
            self.assertEqual(summary["review_labels_sha256"], file_hash(labels))

            sheet["D4"] = "yes"
            workbook.save(workbook_path)
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 1)
            self.assertIn("invalid confirmed informativeness for review 20", invalid.stderr)
            self.assertEqual(list((sample / "p2-01").glob("*/summary.json")), [summary_path])
