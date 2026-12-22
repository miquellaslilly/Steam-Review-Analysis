import unittest
from importlib.util import find_spec


@unittest.skipUnless(all(find_spec(name) for name in ("numpy", "sklearn", "matplotlib", "openpyxl", "simplemma")),
                     "representation comparison extras are required")
class RepresentationComparisonTests(unittest.TestCase):
    def test_lemmatization_keeps_negations_and_game_terms(self):
        from steam_absa.representation_vectors import classical_tokens

        words = classical_tokens("The players aren't running, and never grab pickups without jumping.")
        self.assertIn("run", words)
        self.assertIn("not", words)
        self.assertIn("never", words)
        self.assertIn("without", words)
        self.assertIn("jump", words)
        self.assertNotIn("the", words)
        self.assertNotIn("and", words)

    def test_context_pairs_do_not_cross_fragment_boundaries(self):
        from steam_absa.representation_vectors import context_pairs

        center, context = context_pairs([[0, 1, 2], [], [3, 4], [5]], window=2)
        self.assertEqual(set(zip(center.tolist(), context.tolist())),
                         {(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0), (3, 4), (4, 3)})

    def test_word2vec_uses_only_training_vocabulary_and_is_repeatable(self):
        import numpy as np

        from steam_absa.representation_vectors import WORD2VEC_SETTINGS, fit_word2vec

        training = [["game", "camera", "motion"], ["game", "jump", "controls"]] * 60
        texts = [*training, ["heldoutword"]]
        rows = np.arange(len(training))
        settings = {**WORD2VEC_SETTINGS, "dimensions": 8, "window": 2, "batch_size": 24}
        vectors, vocabulary, _, losses = fit_word2vec(texts, rows, 42, settings)
        repeat, _, _, _ = fit_word2vec(texts, rows, 42, settings)
        self.assertNotIn("heldoutword", vocabulary)
        self.assertLess(losses[-1], losses[0])
        np.testing.assert_array_equal(vectors, repeat)
        np.testing.assert_allclose(np.linalg.norm(vectors[:-1], axis=1), 1.0, atol=1e-6)
        self.assertEqual(np.count_nonzero(vectors[-1]), 0)

    def test_same_holdout_exclusions_for_all_methods(self):
        import numpy as np

        from steam_absa.representations import common_rows, review_test_keys

        index = [{"app_id": 1, "review_id": str(i)} for i in range(1, 5)]
        texts = ["This game has clever puzzles.", "  THIS GAME HAS CLEVER PUZZLES. ", "Fast movement.", "Cool music."]
        test = review_test_keys(index, texts, {(1, "2")}, seed=42)
        self.assertEqual(test, {(1, "1"), (1, "2")})
        train, test_rows, exclusions = common_rows(
            ["Good jumps", "Good jumping", "Bad camera", "Missing audio"],
            [["good", "jump"], ["good", "jump"], ["bad", "camera"], ["missing", "audio"]],
            np.array([True, False, False, False]), np.array([True, True, True, False]), np.ones(4, dtype=bool),
        )
        self.assertEqual((train.tolist(), test_rows.tolist()), ([0], [2]))
        self.assertEqual([row["issues"] for row in exclusions],
                         [["fragment_duplicate_in_train"], ["empty_tfidf_vector"]])
