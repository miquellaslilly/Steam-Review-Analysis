import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("matplotlib"), "sentiment extra is required")
class ExperimentCTests(unittest.TestCase):
    def test_build_review_preserves_mixed_aspect_and_checks_original_quotes(self):
        from steam_absa.experiment_c import build_review, summarize_cohort

        text = "Controller lag spoils jumping. The controls are responsive elsewhere."
        second = text.index("The controls")
        quote = {"segment_id": "1:123:1", "segment_number": 1, "evidence": text[:second-1],
                 "evidence_start_char": 0, "evidence_end_char": second-1, "segment_sentiment": "negative"}
        positive = {"segment_id": "1:123:2", "segment_number": 2, "evidence": text[second:],
                    "evidence_start_char": second, "evidence_end_char": len(text), "segment_sentiment": "positive"}
        reason = {**quote, "reason": "Controller lag", "reason_start_char": 0, "reason_end_char": 14}
        target = {"target": "Controller", "target_start_char": 0, "target_end_char": 10}
        negative_rating = {**quote, "aspect": "controls", "aspect_sentiment": "negative",
                           "targets": [target], "reasons": [reason], "reason_status": "expressed"}
        positive_rating = {**positive, "aspect": "controls", "aspect_sentiment": "positive",
                           "targets": [], "reasons": [], "reason_status": "not_expressed"}
        row = {"app_id": 1, "review_id": "123", "recommended": False, "document_sentiment": "neutral",
               "playtime_at_review": None, "aspects": [negative_rating, positive_rating], "recommendation_reasons": []}
        original = {"review_text": text, "language": "english", "timestamp_created": 1, "timestamp_updated": 1,
                    "playtime_at_review": None, "playtime_forever": 900}
        playtime = {"recommended": False, "document_sentiment": "neutral", "playtime_at_review": None,
                    "playtime_forever": 900, "informativeness": "medium", "group": "Время неизвестно",
                    "time_issue": "missing_playtime_at_review"}
        info = {"informativeness": "medium", "confidence": 0.75, "prediction_source": "model"}
        h2 = {**row, "negative_aspects": ["controls"], "situation": "S2", "divergence": "nonnegative_text_negative_vote"}
        segments = {item["segment_id"]: item for item in (quote, positive)}
        combined = build_review(row, original, segments, info, True, playtime, h2)
        self.assertTrue(combined["hidden_negative_thread"])
        self.assertEqual(combined["aspects"], [negative_rating, positive_rating])
        self.assertEqual(combined["segments"], [quote, positive])
        self.assertIsNone(combined["playtime_at_review"])
        self.assertTrue(combined["included_by_informativeness"])
        cohort = summarize_cohort([combined])
        self.assertEqual(cohort["with_negative_target"], 1)
        self.assertEqual(cohort["with_negative_reason"], 1)
        with self.assertRaisesRegex(ValueError, "differs from the original review"):
            build_review(row, {**original, "review_text": "Changed."}, segments, info, True, playtime, h2)
