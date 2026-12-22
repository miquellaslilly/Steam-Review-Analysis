import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(name) for name in ("numpy", "sklearn", "matplotlib", "openpyxl")),
                     "sentiment extras are required")
class NoveltyTests(unittest.TestCase):
    def test_only_training_support_defines_known_topics(self):
        from steam_absa.novelty import build_sample

        def fragment(ident, split, *aspects):
            return {"app_id": 1, "review_id": ident, "segment_id": f"1:{ident}:1",
                    "split": split, "gold_aspects": [{"aspect": aspect} for aspect in aspects]}

        rows = [
            fragment("1", "train", "controls"),
            fragment("2", "train", "controls", "controls"),
            fragment("3", "train", "camera"),
            fragment("4", "train", "camera", "controls"),
            fragment("5", "validation", "camera"),
            fragment("6", "test", "camera"),
            fragment("7", "test", "humor"),
            fragment("8", "test"),
        ]
        sample, excluded, definition = build_sample(rows, min_known_support=2)
        self.assertEqual(definition, {"known_aspects": ["controls"], "train_aspect_counts": {"camera": 1, "controls": 2}})
        self.assertEqual([row["review_id"] for row in sample if row["used_for_training"]], ["1", "2"])
        self.assertEqual([row["review_id"] for row in sample if row["gold_rare"]], ["3", "5", "6", "7"])
        self.assertEqual([row["reason"] for row in excluded], ["multiple_gold_aspects", "no_gold_aspect"])
        overlap = dict(fragment("1", "test", "camera"), segment_id="1:1:2")
        with self.assertRaisesRegex(ValueError, "review split conflict"):
            build_sample([*rows, overlap], min_known_support=2)

    def test_rare_class_metrics_use_true_as_the_positive_label(self):
        import numpy as np

        from steam_absa.novelty import novelty_metrics

        expected = np.array([True, True, True, False, False])
        predicted = np.array([True, False, False, True, False])
        metrics = novelty_metrics(expected, predicted)
        self.assertEqual([metrics[key] for key in ("tp", "fp", "fn", "tn")], [1, 1, 2, 1])
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], 0.4)
