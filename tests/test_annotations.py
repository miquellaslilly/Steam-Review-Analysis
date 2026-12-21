import unittest

from steam_absa.annotations import select_reviews


def review(game: int, number: int, text: str, recommended: bool) -> dict:
    return {"app_id": game, "review_id": str(number), "review_text_clean": text, "recommended": recommended}


class AnnotationTests(unittest.TestCase):
    def test_selection_reproduces_quotas_and_maximizes_game_coverage(self):
        rows = [
            review(1, 1, "negative only", False),
            review(2, 2, "another negative", False),
            review(2, 3, "positive in mixed game", True),
            review(3, 4, "positive only", True),
            review(4, 5, "  NEGATIVE ONLY  ", True),
            review(4, 6, "different text", True),
        ]
        quotas = {False: 1, True: 3}
        selected = select_reviews(rows, 42, quotas)
        self.assertEqual(selected, select_reviews(list(reversed(rows)), 42, quotas))
        self.assertEqual({row["app_id"] for row in selected}, {1, 2, 3, 4})
        self.assertEqual(sum(row["recommended"] for row in selected), 3)
        self.assertEqual({row["review_id"] for row in selected}, {"1", "3", "4", "6"})

    def test_impossible_quota_reports_error(self):
        with self.assertRaisesRegex(ValueError, "not enough distinct reviews"):
            select_reviews([review(1, 1, "only review", True)], 42, {False: 1})
