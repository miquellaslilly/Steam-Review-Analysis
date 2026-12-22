import unittest
from importlib.util import find_spec

from steam_absa.h2_review import CHECK_FIELDS, REFERENCE_FIELDS, import_judgments, render_review_report


class HumanReviewTests(unittest.TestCase):
    def test_completed_draft_report_preserves_h2_results_and_lists_errors(self):
        base = "# H2\n\nИсходные результаты.\n\n![Ситуации](situations.png)\n\n## Ручная проверка\n\nОжидает проверки."
        meta = {"review_source": "accepted_draft", "status": "complete",
                "checked": {"situation_2": 20, "sole_negative": 10}, "errors": {"situation_2": 1},
                "findings": {"aspect_mismatches": 1, "quote_mismatches": 0}}
        report = render_review_report(base, meta, [{"segment_id": "1:2:3", "aspect": "audio",
                                                     "aspect_sentiment": "negative", "evidence": "Sound | great",
                                                     "notes": "Похвала."}])
        self.assertIn("Исходные результаты.", report)
        self.assertIn("](../../situations.png)", report)
        self.assertIn("| Ситуация 2 | 20 | 20 | 1 |", report)
        self.assertIn("Статус отдельной ручной проверки — ожидает подтверждения.", report)
        self.assertIn("| `1:2:3` | audio | negative | «Sound &#124; great» | Похвала. |", report)

    def test_only_checked_judgments_are_used_and_errors_are_retained(self):
        samples = [{key: value for key, value in zip(REFERENCE_FIELDS, (
            f"case-{index}", "situation_2", 1, str(index), f"1:{index}:1", "controls", "negative", "Broken controls.",
        ), strict=True)} for index in (1, 2)]
        draft = {**samples[0], **dict.fromkeys(CHECK_FIELDS, "")}
        checked = {**samples[1], "checked": "yes", "aspect_present": "no", "quote_present": "yes", "notes": "Wrong aspect"}
        (result,) = import_judgments(samples, iter([draft, checked]))
        self.assertTrue(result["parse_error"])
        self.assertEqual(result["app_id"], 1)
        self.assertEqual(result["notes"], "Wrong aspect")
        for invalid in ({**checked, "quote_present": ""}, {**checked, "evidence": "changed"}):
            with self.assertRaises(ValueError):
                import_judgments(samples, iter([invalid]))


@unittest.skipUnless(find_spec("matplotlib"), "sentiment extra is required")
class RecommendationAnalysisTests(unittest.TestCase):
    def test_situations_record_overlaps_and_leave_unclassified_reviews_visible(self):
        from steam_absa.h2 import situations

        self.assertEqual(situations(False, "neutral", 0, 1), ["S1", "S2"])
        self.assertEqual(situations(True, "positive", 2, 1), ["S3", "S4"])
        self.assertEqual(situations(False, "negative", 0, 0), [])
        self.assertEqual(situations(False, "negative", 1, 1), ["S1"])

    def test_associations_use_all_recommendations_and_require_other_aspects_for_strict_sole_group(self):
        from steam_absa.h2 import association_tables, classify_review

        expected = "Control bindings are broken."
        rating = {"aspect": "controls", "aspect_sentiment": "negative", "evidence": expected,
                  "evidence_start_char": 0, "evidence_end_char": len(expected), "segment_id": "1:10:1", "reasons": []}
        row = {"app_id": 1, "review_id": "10", "recommended": False, "document_sentiment": "neutral",
               "aspects": [rating, {**rating, "aspect_sentiment": "positive"},
                           {**rating, "aspect": "camera", "aspect_sentiment": "neutral"}], "recommendation_reasons": []}
        mixed = classify_review(row, expected)
        self.assertEqual(mixed["situation"], "S2")
        self.assertEqual(len(mixed["aspects"]), 3)
        self.assertEqual(mixed["positive_aspects"], [])
        with self.assertRaises(ValueError):
            classify_review(row, "Different review.")
        only = classify_review({**row, "recommended": True, "aspects": [rating]}, expected)
        self.assertFalse(only["sole_negative_with_other_aspects"])
        baseline = classify_review({**row, "aspects": [], "recommended": True}, expected)
        support = classify_review({**row, "aspects": []}, expected)
        values = {item["aspect"]: item for item in association_tables([mixed, only, baseline, support])}["controls"]
        self.assertEqual(values["aspect_negative_total"], 2)
        self.assertEqual(values["difference_pp"], 0)
        self.assertEqual(values["sole_negative_total"], 2)
        self.assertEqual(values["sole_with_others_total"], 1)
        self.assertEqual(values["sole_difference_pp"], 50)
        self.assertTrue(values["small_group"])
