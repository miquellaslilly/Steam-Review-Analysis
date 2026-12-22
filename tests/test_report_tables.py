import unittest

from steam_absa.report_tables import applied_associations, strict_group


def review(ident, *, negative=True, outside_negative=False, vote=False):
    return {"app_id": 1, "review_id": ident, "recommended": vote, "document_sentiment": "positive",
            "review_text": "The controls are clunky. The story is fun.",
            "aspects": [{"aspect": "controls", "aspect_sentiment": "negative" if negative else "positive",
                         "segment_id": f"1:{ident}:1", "evidence": "The controls are clunky.",
                         "evidence_start_char": 0, "evidence_end_char": 24, "reasons": []},
                        {"aspect": "story", "aspect_sentiment": "positive", "segment_id": f"1:{ident}:2"}],
            "segments": [{"segment_id": f"1:{ident}:1", "segment_sentiment": "negative" if negative else "positive"},
                         {"segment_id": f"1:{ident}:2", "segment_sentiment": "negative" if outside_negative else "positive"}]}


class ReportTableTests(unittest.TestCase):
    def test_strict_groups_require_another_aspect_and_exclude_negative_fragments_elsewhere(self):
        matching = review("1")
        outside = review("2", outside_negative=True)
        base = review("3", negative=False, vote=True)
        self.assertEqual(strict_group(matching), "controls")
        self.assertIsNone(strict_group(outside))
        self.assertIsNone(strict_group({**matching, "aspects": matching["aspects"][:1]}))
        self.assertEqual(strict_group(base), "baseline")
        self.assertIsNone(strict_group({**base, "recommended": None}))

    def test_applied_counts_keep_error_examples_out_without_changing_the_group(self):
        matching, base = review("1"), review("2", negative=False, vote=True)
        metrics, members, excerpts, background = applied_associations([matching, base], {(1, "1")})
        self.assertEqual(metrics[0]["difference_pp"], 100)
        self.assertTrue(metrics[0]["small_group"])
        self.assertEqual([(row["review_id"], row["group"]) for row in members], [("2", "baseline"), ("1", "controls")])
        self.assertEqual(background, {"reviews": 1, "not_recommended": 0, "rate": 0})
        self.assertEqual(excerpts, {})
        _, _, excerpts, _ = applied_associations([matching, base], set())
        self.assertEqual(excerpts["controls"]["evidence"], matching["review_text"][:24])
