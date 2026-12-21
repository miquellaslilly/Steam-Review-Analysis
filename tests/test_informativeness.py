import json
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from steam_absa.artifacts import file_hash, json_bytes, read_jsonl, write_jsonl


@unittest.skipUnless(all(find_spec(name) for name in ("joblib", "matplotlib", "numpy", "sklearn")),
                     "sentiment extra is required")
class InformativenessTests(unittest.TestCase):
    def test_cli_scores_corpus_and_keeps_selection_outside_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "config.yaml"
            config.write_bytes(json_bytes({"app_id": 1, "language": "english", "seed": 42, "review_limit": 300,
                                           "embedding_model": "fixture", "data_dir": "data", "results_dir": "results"}))
            annotation_dir = root / "data/annotations/sample"
            source = root / "data/processed/sample/reviews.jsonl"
            reviews, labels = [], []
            examples = {"low": "Good game", "medium": "Fun jumping controls", "high": "Camera clips near moving walls"}
            for name, template in examples.items():
                for index in range(12):
                    key = {"app_id": 1, "review_id": str(100 + len(reviews))}
                    reviews.append({**key, "review_text_clean": f"{template} {index}", "recommended": True})
                    labels.append({**key, "checked": "yes", "informativeness": name, "spam_or_irrelevant": "no"})
            reviews.append({"app_id": 1, "review_id": "200", "review_text_clean": "", "recommended": False})
            write_jsonl(source, reviews)
            original = source.read_bytes()
            sample = annotation_dir / "sample_reviews.jsonl"
            write_jsonl(sample, reviews[:-1])
            (annotation_dir / "sample_summary.json").write_bytes(json_bytes({
                "stage": "P1-07", "run_id": "sample", "reviews": len(labels), "input_sha256": file_hash(source),
            }))
            labeled = annotation_dir / "p2-01/imported/review_labels.jsonl"
            write_jsonl(labeled, labels)
            labeled.with_name("summary.json").write_bytes(json_bytes({
                "stage": "P2-01", "run_id": "sample", "candidate_reviews": len(labels), "imported_reviews": len(labels),
                "review_labels_sha256": file_hash(labeled),
                "source": {"sample_reviews_sha256": file_hash(sample), "processed_reviews_sha256": file_hash(source)},
            }))

            command = ["steam-absa", "train-informativeness", "--config", str(config), "--run-id", "sample",
                       "--annotation-run", "imported"]
            subprocess.run(command, capture_output=True, text=True, check=True)
            runs = root / "result/p2-02/sample"
            (directory,) = runs.iterdir()
            original_summary = (directory / "summary.json").read_bytes()
            subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(len(list(runs.iterdir())), 2)
            self.assertEqual((directory / "summary.json").read_bytes(), original_summary)
            summary = json.loads((directory / "summary.json").read_bytes())
            predictions = {row["review_id"]: row for row in read_jsonl(directory / "predictions.jsonl")}
            decisions = {row["review_id"]: row for row in read_jsonl(directory / "selection.jsonl")}
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(predictions.keys(), decisions.keys())
            self.assertEqual(predictions.keys(), {row["review_id"] for row in reviews})
            for key, prediction in predictions.items():
                self.assertEqual(decisions[key]["included"], prediction["informativeness"] in ("medium", "high"))
            self.assertEqual(predictions["200"]["prediction_source"], "empty_text_rule")
            self.assertFalse(decisions["200"]["included"])

            splits = {row["review_id"]: row["split"] for row in read_jsonl(directory / "splits.jsonl")}
            heldout = read_jsonl(directory / "test_predictions.jsonl")
            self.assertEqual(len(splits), len(labels))
            self.assertEqual({row["review_id"] for row in heldout}, {key for key, split in splits.items() if split == "test"})
            self.assertTrue(all(row["checked"] == "yes" for row in heldout))
            self.assertEqual(sum(sum(row) for row in summary["test"][summary["selected_model"]]["confusion_matrix"]),
                             len(heldout))
