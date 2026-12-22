import unittest
from datetime import datetime
from importlib.util import find_spec


@unittest.skipUnless(find_spec("matplotlib"), "sentiment extras are required")
class TemporalTests(unittest.TestCase):
    def test_calendar_boundaries_shared_games_and_review_exclusions(self):
        from steam_absa.temporal import temporal_sample

        def review(ident, game, date, text=None):
            return {"app_id": game, "review_id": ident, "review_text": text or f"Review {ident}",
                    "timestamp_created": int(datetime.fromisoformat(date + "T00:00:00+00:00").timestamp())}

        rows = [
            review("1", 10, "2024-12-01"),
            review("2", 10, "2025-06-01"),
            review("3", 10, "2025-12-01"),
            review("4", 20, "2025-08-03"),
            review("5", 10, "2025-09-10", text="known training text"),
            review("6", 10, "2025-03-01", text=" KNOWN TRAINING TEXT "),
            review("7", 10, "2025-05-01", text="Repeated text"),
            review("8", 10, "2025-07-01", text="repeated text"),
        ]
        cohorts, excluded, selection = temporal_sample(rows, {(10, "5")})
        self.assertEqual(selection["games"], [10])
        self.assertEqual(selection["periods"], {
            "earlier": {"start": "2024-12-01", "end_exclusive": "2025-06-01"},
            "later": {"start": "2025-06-01", "end_exclusive": "2025-12-01"},
        })
        self.assertEqual({name: [row["review_id"] for row in group] for name, group in cohorts.items()},
                         {"earlier": ["1"], "later": ["2"]})
        self.assertEqual({row["review_id"]: row["reason"] for row in excluded}, {
            "3": "outside_periods", "4": "game_missing_in_other_period", "5": "supervised_split",
            "6": "duplicate_of_supervised_review", "7": "repeated_review_text", "8": "repeated_review_text",
        })

    def test_missing_dates_leave_a_reason_in_the_exclusion_log(self):
        from steam_absa.temporal import temporal_sample

        row = {"app_id": 10, "review_id": "1", "timestamp_created": None, "review_text": "A test review."}
        cohorts, excluded, selection = temporal_sample([row], set())
        self.assertEqual(cohorts, {"earlier": [], "later": []})
        self.assertEqual(selection["periods"], {})
        self.assertEqual(excluded, [{"app_id": 10, "review_id": "1", "reason": "missing_timestamp"}])
