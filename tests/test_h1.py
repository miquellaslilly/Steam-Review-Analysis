import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(name) for name in ("matplotlib", "numpy", "openpyxl", "sklearn")),
                     "sentiment extra is required")
class InformativenessComparisonTests(unittest.TestCase):
    def test_excluded_gold_aspects_still_count_in_shared_test_recall(self):
        from steam_absa.h1 import evaluate_aspects

        kept = {"app_id": 1, "review_id": "10", "segment_id": "1:10:1"}
        removed = {"app_id": 2, "review_id": "10", "segment_id": "2:10:1"}
        kept_rating = {"segment_id": kept["segment_id"], "aspect": "camera"}
        removed_rating = {"segment_id": removed["segment_id"], "aspect": "controls"}
        test = {
            kept["segment_id"]: {**kept, "gold": [{"aspect": "camera"}]},
            removed["segment_id"]: {**removed, "gold": [{"aspect": "controls"}]},
        }
        reviews = [
            {**kept, "aspects": [kept_rating, kept_rating]},
            {**removed, "aspects": [removed_rating, {**removed_rating, "aspect": "graphics"}]},
        ]
        scores, cases = evaluate_aspects(test, reviews, reviews[:1], {(1, "10"): True, (2, "10"): False})
        self.assertEqual(scores["gold_aspects_excluded"], 1)
        self.assertEqual(scores["full"]["recall"], 1.0)
        self.assertEqual(scores["filtered"]["precision"], 1.0)
        self.assertEqual(scores["filtered"]["recall"], 0.5)
        self.assertEqual(scores["filtered_kept_only"]["recall"], 1.0)
        self.assertEqual(cases[1]["predicted_full"], ["controls", "graphics"])
        self.assertEqual(cases[1]["predicted_filtered"], [])
