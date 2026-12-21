import importlib.util
import unittest

from steam_absa.config import ClusteringConfig


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "clustering extra is required")
class ClusterTests(unittest.TestCase):
    def test_elbow_and_noise_are_measured_separately(self):
        import numpy as np

        from steam_absa.cluster_algorithms import elbow_k, partition_metrics, partition_stability, score_labels

        self.assertEqual(elbow_k([
            {"k": 2, "inertia": 100}, {"k": 4, "inertia": 40}, {"k": 6, "inertia": 30},
        ]), 4)
        labels = np.array([3, 3, 9, 9, -1])
        metrics = partition_metrics(labels)
        self.assertEqual(metrics["clusters"], 2)
        self.assertEqual(metrics["noise_count"], 1)
        self.assertAlmostEqual(metrics["noise_fraction"], 0.2)
        self.assertEqual(partition_stability(labels, np.array([8, 8, 2, 2, -1]))["co_cluster_jaccard"], 1)
        self.assertEqual(score_labels(np.zeros((5, 5)), np.full(5, -1)), (None, 0))

    def test_sparse_dbscan_preserves_exact_duplicates_and_matches_direct_fit(self):
        import numpy as np
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors
        from threadpoolctl import threadpool_limits

        from steam_absa.cluster_algorithms import radius_graph

        points = np.array([[0, 0], [0, 0], [0.02, 0], [1, 1], [1, 1.01], [1.01, 1], [3, 3]], dtype=np.float32)
        with threadpool_limits(limits=1):
            neighbors = NearestNeighbors(algorithm="brute", metric="euclidean", n_jobs=1).fit(points)
            graph = radius_graph(neighbors, points, 0.1)
            sparse_labels = DBSCAN(eps=0.05, min_samples=3, metric="precomputed").fit_predict(graph)
            direct_labels = DBSCAN(eps=0.05, min_samples=3, metric="euclidean").fit_predict(points)
        np.testing.assert_array_equal(sparse_labels, direct_labels)
        np.testing.assert_array_equal(sparse_labels, [0, 0, 0, 1, 1, 1, -1])

    def test_sampling_is_repeatable_and_disjoint(self):
        import numpy as np

        from steam_absa.cluster_algorithms import sample_rows

        settings = ClusteringConfig(tuning_sample_size=20, score_sample_size=8)
        tuning, score = sample_rows(50, settings, 42)
        again = sample_rows(50, settings, 42)
        np.testing.assert_array_equal(tuning, again[0])
        np.testing.assert_array_equal(score, again[1])
        self.assertEqual((len(tuning), len(score)), (20, 8))
        self.assertFalse(set(tuning) & set(score))
