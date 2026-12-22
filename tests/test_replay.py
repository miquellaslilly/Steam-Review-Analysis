import tempfile
import unittest
from pathlib import Path

from steam_absa.replay_comparison import equal, equivalent_jsonl
from steam_absa.replay_splits import partitions, split_audit


class ReplayTests(unittest.TestCase):
    def test_review_ids_and_normalized_text_overlaps_are_reported(self):
        examples = [
            {"app_id": 1, "review_id": "71", "split": "train"},
            {"segment_id": "2:71:4", "split": "test"},
            {"segment_id": "1:23:1", "split": "test"},
            {"segment_id": "1:24:2", "split": "validation"},
        ]
        summary, evidence = split_audit("test", partitions(examples), {"71": "duplicate", "23": "duplicate", "24": "unique"})
        self.assertEqual(summary["train_test_id_overlap"], 1)
        self.assertEqual(summary["train_test_text_overlap"], 1)
        self.assertEqual(summary["validation_test_text_overlap"], 0)
        self.assertEqual({(row["reason"], row["review_id"]) for row in evidence},
                         {("review_id", "71"), ("normalized_review_text", "71"), ("normalized_review_text", "23")})

    def test_jsonl_comparison_keeps_extra_records_and_uses_absolute_float_tolerance(self):
        self.assertTrue(equal(0.5, 0.500000000001))
        self.assertFalse(equal(0.5, 0.50000001))
        self.assertFalse(equal("001", "1"))
        with tempfile.TemporaryDirectory() as temporary:
            left, right = Path(temporary) / "before", Path(temporary) / "after"
            left.write_text('{"score": 0.5}\n')
            right.write_text('{"score": 0.500000000001}\n')
            self.assertTrue(equivalent_jsonl(left, right))
            right.write_text('{"score": 0.5}\n{"score": 0.5}\n')
            self.assertFalse(equivalent_jsonl(left, right))
