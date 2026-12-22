import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(name) for name in ("matplotlib", "numpy", "openpyxl", "sklearn")),
                     "sentiment extra is required")
class SentimentComparisonTests(unittest.TestCase):
    def test_fragment_accuracy_and_equal_review_accuracy_use_different_denominators(self):
        from steam_absa.h4 import local_metrics, outcome_counts

        one = {"app_id": 1, "review_id": "10", "gold_sentiment": "negative", "a": "neutral", "b": "negative"}
        many = {"app_id": 2, "review_id": "10", "gold_sentiment": "positive", "a": "positive", "b": "positive"}
        fragments = [one, many, {**many, "b": "neutral"}, many]
        self.assertEqual(local_metrics(fragments, "a")["accuracy"], 0.75)
        self.assertEqual(local_metrics(fragments, "a")["equal_review_accuracy"], 0.5)
        self.assertEqual(outcome_counts(fragments),
                         {"both_correct": 2, "only_a_correct": 1, "only_b_correct": 1, "both_incorrect": 0})

    def test_disagreements_keep_model_and_human_labels_separate(self):
        from steam_absa.h4 import analyze_disagreements

        first = {"app_id": 1, "review_id": "20", "recommended": False,
                 "gold_document_sentiment": "negative", "predicted_document_sentiment": "positive"}
        second = {"app_id": 1, "review_id": "21", "recommended": True,
                  "gold_document_sentiment": "negative", "predicted_document_sentiment": "neutral"}
        unknown = {**first, "review_id": "22", "recommended": None}
        cases, counts = analyze_disagreements([first, second, unknown], [])
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["model_disagreement"], "nonnegative_text_negative_vote")
        self.assertIsNone(cases[0]["human_disagreement"])
        self.assertIsNone(cases[1]["model_disagreement"])
        self.assertEqual(cases[1]["human_disagreement"], "negative_text_positive_vote")
        self.assertEqual(counts["unknown_votes"], 1)
