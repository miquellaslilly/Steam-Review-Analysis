"""Fit and tune independent text clustering algorithms."""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.sparse import vstack
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import euclidean_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors, sort_graph_by_row_values

from .config import ClusteringConfig


LOGGER = logging.getLogger(__name__)
MAX_GRAPH_EDGES = 12_000_000


@dataclass
class ClusterFit:
    labels: np.ndarray
    tuning: list[dict]
    parameters: dict
    selection: dict
    stability: dict


def sample_rows(count: int, config: ClusteringConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if count < 6:
        raise ValueError("clustering requires at least six segments")
    order = np.random.default_rng(seed).permutation(count)
    score_size = min(config.score_sample_size, max(3, count // 4))
    return order[score_size:score_size + config.tuning_sample_size], order[:score_size]


def partition_metrics(labels: np.ndarray) -> dict:
    assigned = labels[labels >= 0]
    _, sizes = np.unique(assigned, return_counts=True)
    return {
        "clusters": len(sizes),
        "noise_count": int(len(labels) - len(assigned)),
        "noise_fraction": float(1 - len(assigned) / len(labels)),
        "largest_cluster_size": int(sizes.max()) if len(sizes) else 0,
        "largest_cluster_fraction_assigned": float(sizes.max() / len(assigned)) if len(sizes) else None,
    }


def score_labels(distances: np.ndarray, labels: np.ndarray) -> tuple[float | None, int]:
    assigned = np.flatnonzero(labels >= 0)
    classes = np.unique(labels[assigned])
    if not 2 <= len(classes) < len(assigned):
        return None, len(assigned)
    score = silhouette_score(distances[np.ix_(assigned, assigned)], labels[assigned], metric="precomputed")
    return float(score), len(assigned)


def score_distances(vectors: np.ndarray, rows: np.ndarray) -> np.ndarray:
    distances = euclidean_distances(vectors[rows])
    np.fill_diagonal(distances, 0)
    return distances


def elbow_k(grid: list[dict]) -> int:
    if len(grid) <= 2:
        return grid[0]["k"]
    first, last = grid[0], grid[-1]
    extent = first["inertia"] - last["inertia"]
    if extent <= 0:
        return first["k"]
    middle = max(grid[1:-1], key=lambda row: (
        (first["inertia"] - row["inertia"]) / extent - (row["k"] - first["k"]) / (last["k"] - first["k"])
    ))
    return middle["k"]


def partition_stability(left: np.ndarray, right: np.ndarray) -> dict:
    """Compare co-clustered pairs without requiring matching label IDs."""
    shared = (left >= 0) & (right >= 0)
    a, b = left[shared], right[shared]

    def count_pairs(values: np.ndarray) -> int:
        _, counts = np.unique(values, axis=0, return_counts=True)
        return int(np.sum(counts * (counts - 1) // 2, dtype=np.int64))

    both = count_pairs(np.column_stack((a, b)))
    union = count_pairs(a) + count_pairs(b) - both
    return {
        "co_cluster_jaccard": both / union if union else None,
        "jointly_assigned": int(shared.sum()),
        "noise_agreement": float(np.mean((left < 0) == (right < 0))),
    }


def fit_kmeans(
    vectors: np.ndarray, config: ClusteringConfig, seed: int, tuning_rows: np.ndarray, score_rows: np.ndarray,
) -> ClusterFit:
    training = vectors[tuning_rows]
    model_seed = seed % (2 ** 32)
    distances = score_distances(vectors, score_rows)
    grid = []
    for k in config.k_candidates:
        if k >= len(training):
            continue
        model = KMeans(n_clusters=k, n_init=3, max_iter=150, random_state=model_seed, algorithm="lloyd").fit(training)
        labels = model.predict(vectors[score_rows])
        score, count = score_labels(distances, labels)
        grid.append({"k": k, "inertia": float(model.inertia_), "silhouette": score, "scored_segments": count})
        LOGGER.info("K-Means grid k=%d inertia=%.2f silhouette=%s", k, model.inertia_, score)
    if not grid:
        raise ValueError("no K-Means candidate is smaller than the tuning sample")
    elbow = elbow_k(grid)
    position = next(i for i, row in enumerate(grid) if row["k"] == elbow)
    neighborhood = grid[max(position - 1, 0):position + 2]
    scored = [row for row in neighborhood if row["silhouette"] is not None]
    chosen = max(scored, key=lambda row: (row["silhouette"], -row["k"])) if scored else grid[position]
    k = chosen["k"]
    params = {"n_clusters": k, "n_init": 5, "max_iter": 150, "random_state": model_seed, "algorithm": "lloyd"}
    fitted = KMeans(**params).fit(vectors)
    alternate_seed = (seed + 1) % (2 ** 32)
    alternate = KMeans(**{**params, "random_state": alternate_seed}).fit(vectors)
    return ClusterFit(
        fitted.labels_, grid, params,
        {"elbow_k": elbow, "rule": "best_silhouette_at_elbow_or_neighbor", "grid_n_init": 3,
         "full_inertia": float(fitted.inertia_), "iterations": int(fitted.n_iter_)},
        {"method": "alternate_seed", "alternate_seed": alternate_seed,
         **partition_stability(fitted.labels_[score_rows], alternate.labels_[score_rows])},
    )


def radius_graph(neighbors: NearestNeighbors, vectors: np.ndarray, radius: float):
    blocks = []
    edges = 0
    for start in range(0, len(vectors), 1024):
        block = neighbors.radius_neighbors_graph(
            vectors[start:start + 1024], radius=radius, mode="distance", sort_results=True,
        )
        edges += block.nnz
        if edges > MAX_GRAPH_EDGES:
            raise ValueError("DBSCAN radius graph exceeds memory budget; lower clustering.dbscan_quantiles")
        blocks.append(block)
    graph = vstack(blocks, format="csr")
    return sort_graph_by_row_values(graph, copy=False, warn_when_not_sorted=False)


def fit_dbscan(
    vectors: np.ndarray, config: ClusteringConfig, seed: int, tuning_rows: np.ndarray, score_rows: np.ndarray,
) -> ClusterFit:
    neighbors = NearestNeighbors(metric="euclidean", algorithm="brute", n_jobs=1).fit(vectors)
    min_samples = [n for n in config.dbscan_min_samples if n <= len(vectors)]
    if not min_samples:
        raise ValueError("no DBSCAN min_samples candidate fits the corpus")
    distances, _ = neighbors.kneighbors(vectors[tuning_rows], n_neighbors=max(min_samples))
    candidates = {}
    for minimum in min_samples:
        for quantile in config.dbscan_quantiles:
            radius = round(max(float(np.quantile(distances[:, minimum - 1], quantile)), 1e-6), 6)
            candidates.setdefault((radius, minimum), []).append(quantile)
    max_radius = max(radius for radius, _ in candidates)
    LOGGER.info("DBSCAN building exact sparse Euclidean graph to radius %.6f", max_radius)
    graph = radius_graph(neighbors, vectors, max_radius)
    LOGGER.info("DBSCAN radius graph has %d entries", graph.nnz)
    distances = score_distances(vectors, score_rows)
    grid = []
    best = None
    best_rank = None
    chosen_labels = None
    for (radius, minimum), quantiles in sorted(candidates.items()):
        labels = DBSCAN(eps=radius, min_samples=minimum, metric="precomputed", n_jobs=1).fit_predict(graph)
        metrics = partition_metrics(labels)
        score, count = score_labels(distances, labels[score_rows])
        coverage = 1 - metrics["noise_fraction"]
        weighted = score * coverage if score is not None else None
        balanced = metrics["clusters"] >= 2 and metrics["largest_cluster_fraction_assigned"] <= 0.5
        row = {"eps": radius, "min_samples": minimum, "quantiles": quantiles, **metrics,
               "silhouette": score, "scored_segments": count, "coverage_weighted_silhouette": weighted,
               "balanced": balanced}
        grid.append(row)
        rank = (score is not None, balanced, weighted if weighted is not None else -1, coverage)
        if best_rank is None or rank > best_rank:
            best, best_rank, chosen_labels = row, rank, labels
        LOGGER.info("DBSCAN eps=%.6f min_samples=%d clusters=%d noise=%.2f%%",
                    radius, minimum, metrics["clusters"], 100 * metrics["noise_fraction"])

    params = {"eps": best["eps"], "min_samples": best["min_samples"], "metric": "euclidean"}
    perm = np.random.default_rng(seed + 1).permutation(len(vectors))
    reordered = sort_graph_by_row_values(graph[perm][:, perm], copy=False, warn_when_not_sorted=False)
    comparison = np.empty_like(chosen_labels)
    comparison[perm] = DBSCAN(
        eps=params["eps"], min_samples=params["min_samples"], metric="precomputed", n_jobs=1,
    ).fit_predict(reordered)
    return ClusterFit(
        chosen_labels, grid, params,
        {"rule": "measurable_silhouette_then_balance_then_coverage_weighted_silhouette",
         "balanced_solution": best["balanced"], "graph_radius": max_radius, "graph_entries": graph.nnz},
        {"method": "permute_input_order", "permutation_seed": seed + 1,
         **partition_stability(chosen_labels[score_rows], comparison[score_rows])},
    )
