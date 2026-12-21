import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from steam_absa.audit import read_jsonl
from steam_absa.cli import main
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.document_annotations import DOCUMENT_LABELS, load_document_annotations


@unittest.skipUnless(
    all(find_spec(name) for name in ("joblib", "matplotlib", "numpy", "openpyxl", "sklearn")),
    "sentiment extra is required",
)
class DocumentSentimentTests(unittest.TestCase):
    def setUp(self):
        from openpyxl import Workbook

        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.sample = self.root / "data/annotations/sample"
        self.annotation = self.root / "annotation.xlsx"
        self.rows = []
        self.expected = {}
        self.book = Workbook()
        self.addCleanup(self.book.close)
        self.sheet = self.book.active
        self.sheet.title = "Отзывы"
        self.sheet.append(("Разметка",))
        self.sheet.append(("document_sentiment", "app_id", "recommended", "review_id", "checked"))
        words = {"negative": "broken sluggish", "neutral": "ordinary variable", "positive": "excellent polished"}
        for sentiment, text in words.items():
            for index in range(12):
                self.add_review(f"{text} levels in review {index}", sentiment)
        self.add_review(self.rows[0]["review_text_clean"].upper(), "positive")
        self.add_review("never used token", "unconfirmed label", checked="no")
        write_jsonl(self.sample / "sample_reviews.jsonl", self.rows)
        (self.sample / "sample_summary.json").write_bytes(json_bytes({
            "stage": "P1-07", "run_id": "sample", "reviews": len(self.rows), "input_sha256": "fixture",
        }))
        self.book.save(self.annotation)

    def add_review(self, text: str, sentiment: str, checked: str = "yes") -> None:
        review_id = str(100 + len(self.rows))
        self.rows.append({"app_id": 1, "review_id": review_id, "review_text_clean": text, "recommended": True})
        self.sheet.append((sentiment, 1, True, review_id, checked))
        self.expected[review_id] = sentiment

    def test_import_rejects_repeated_review_ids(self):
        self.sheet.append(("positive", 1, True, "100", "yes"))
        self.book.save(self.annotation)
        with self.assertRaisesRegex(ValueError, "duplicate review_id"):
            load_document_annotations(self.sample, self.annotation, run_id="sample")

    def test_cli_trains_on_human_labels_and_saves_disjoint_splits(self):
        from joblib import load

        config = self.root / "config.yaml"
        config.write_bytes(json_bytes({
            "data_dir": "data", "results_dir": "results", "app_id": 1, "review_limit": 300,
            "language": "english", "seed": 42, "embedding_model": "fixture",
        }))
        args = ["steam-absa", "train", "--config", str(config), "--run-id", "sample",
                "--annotations", str(self.annotation)]
        with patch.object(sys, "argv", args):
            main()
        (summary_path,) = (self.root / "results/sentiment/sample").glob("*/summary.json")
        directory = summary_path.parent
        summary = json.loads(summary_path.read_bytes())
        self.assertEqual(summary["seed"], 42)
        self.assertEqual(summary["exclusions"], {"duplicate_text": 1, "not_checked": 1})
        self.assertEqual(summary["bert"]["status"], "unavailable")
        splits = read_jsonl(directory / "splits.jsonl")
        self.assertEqual(len({row["review_id"] for row in splits}), len(splits))
        self.assertEqual(len(splits), 36)
        for name in ("train", "validation", "test"):
            self.assertEqual({row["document_sentiment"] for row in splits if row["split"] == name},
                             set(DOCUMENT_LABELS))
        predictions = read_jsonl(directory / "test_predictions.jsonl")
        self.assertEqual({row["review_id"] for row in predictions},
                         {row["review_id"] for row in splits if row["split"] == "test"})
        for row in predictions:
            self.assertEqual(row["document_sentiment"], self.expected[row["review_id"]])
        for name in ("logistic_regression", "linear_svm"):
            model = load(directory / f"{name}.joblib")
            self.assertEqual(set(model.classes_), set(DOCUMENT_LABELS))
            self.assertEqual(sum(sum(row) for row in summary["models"][name]["test"]["confusion_matrix"]),
                             len(predictions))
