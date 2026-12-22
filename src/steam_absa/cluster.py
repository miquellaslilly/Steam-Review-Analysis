"""Run P1-09 on the P1-08 segment vectors and publish traceable results."""

import csv
import logging
import os
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import file_hash, json_bytes, publish_directory, read_jsonl, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .embed import cached_summary, embedding_cache_settings, load_inputs

if TYPE_CHECKING:
    import numpy as np

    from .cluster_algorithms import ClusterFit


LOGGER = logging.getLogger(__name__)


def csv_rows(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def describe_clusters(
    vectors: np.ndarray, labels: np.ndarray, texts: list[str], index: list[dict],
) -> list[dict]:
    import numpy as np
    from scipy.sparse import issparse
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2, max_features=40000)
    try:
        weights = vectorizer.fit_transform(texts)
        terms = vectorizer.get_feature_names_out()
    except ValueError as error:
        if "empty vocabulary" not in str(error) and "no terms remain" not in str(error).lower():
            raise
        weights, terms = None, None

    clusters = []
    for cluster_id in np.unique(labels):
        members = np.flatnonzero(labels == cluster_id)
        keywords = []
        examples = []
        if cluster_id >= 0:
            values = vectors[members]
            center = values.mean(axis=0)
            if issparse(values):
                # The squared norm of the center is constant within this cluster.
                distance = np.asarray(values.multiply(values).sum(axis=1)).ravel() - 2 * (
                    values @ np.asarray(center).ravel()
                )
            else:
                distance = np.sum((values - center) ** 2, axis=1)
            representatives = members[np.argsort(distance, kind="stable")[:5]]
            examples = [{
                **{field: index[row][field] for field in ("app_id", "review_id", "segment_id")},
                "segment_text": texts[row],
            } for row in representatives]
            if weights is not None:
                scores = np.asarray(weights[members].mean(axis=0)).ravel()
                used = np.flatnonzero(scores > 0)
                best = used[np.argsort(-scores[used], kind="stable")[:8]]
                keywords = terms[best].tolist()
        clusters.append({
            "cluster_id": int(cluster_id), "size": len(members), "fraction": len(members) / len(labels),
            "is_noise": bool(cluster_id < 0), "keywords": keywords, "examples": examples,
        })
    return clusters


def save_tuning_plot(path: Path, algorithm: str, fit: ClusterFit) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent.parent / "matplotlib"))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(10.5, 4), layout="constrained")
    FigureCanvasAgg(figure)
    left, right = figure.subplots(1, 2)
    if algorithm == "kmeans":
        x = [row["k"] for row in fit.tuning]
        left.plot(x, [row["inertia"] for row in fit.tuning], marker="o", color="#285776")
        right.plot(x, [row["silhouette"] for row in fit.tuning], marker="o", color="#285776")
        left.axvline(fit.selection["elbow_k"], color="#B27120", linestyle="--", label="Elbow")
        right.axvline(fit.parameters["n_clusters"], color="#B27120", linestyle="--", label="Selected k")
        left.set(xlabel="Number of clusters (k)", ylabel="Tuning sample inertia", title="Elbow method")
        right.set(xlabel="Number of clusters (k)", ylabel="Silhouette", title="Validation sample")
        left.legend()
        right.legend()
    else:
        for minimum in sorted({row["min_samples"] for row in fit.tuning}):
            rows = [row for row in fit.tuning if row["min_samples"] == minimum]
            x = [row["eps"] for row in rows]
            left.plot(x, [100 * row["noise_fraction"] for row in rows], marker="o", label=f"min_samples={minimum}")
            right.plot(x, [row["coverage_weighted_silhouette"] for row in rows], marker="o")
        for axis in (left, right):
            axis.axvline(fit.parameters["eps"], color="#555555", linestyle="--", alpha=0.6)
            axis.set_xlabel("Euclidean radius (eps)")
        left.set(ylabel="Noise (%)", title="Unassigned segments")
        right.set(ylabel="Silhouette × coverage", title="Selection score")
        left.legend()
    for axis in (left, right):
        axis.grid(axis="y", alpha=0.2)
    figure.savefig(path, dpi=160)


def report_text(summary: dict, clusters: list[dict]) -> str:
    name = "K-Means" if summary["algorithm"] == "kmeans" else "DBSCAN"
    params = summary["parameters"]
    if summary["algorithm"] == "kmeans":
        tuning = (
            f"Локоть кривой инерции находится при k = {summary['selection']['elbow_k']}. "
            f"По силуэту при сравнении этой точки с соседними значениями выбрано k = {params['n_clusters']}."
        )
    else:
        tuning = (
            f"Выбраны eps = {params['eps']:.6f} и min_samples = {params['min_samples']}. "
            "Среди вариантов с измеримым силуэтом приоритет отдан тем, где крупнейший кластер "
            "содержит не более половины сгруппированных фраз. Далее сравнивался силуэт, умноженный на покрытие."
        )
        if not summary["selection"]["balanced_solution"]:
            tuning += " Ни один вариант с измеримым силуэтом не уложился в ограничение на крупнейший кластер."
    score = summary["silhouette"]
    score_text = f"{score:.4f}" if score is not None else "не определён"
    stable = summary["stability"]["co_cluster_jaccard"]
    stable_text = f"{stable:.4f}" if stable is not None else "не определён"
    biggest = sorted((row for row in clusters if not row["is_noise"]), key=lambda row: -row["size"])[:10]
    return "\n".join([
        f"# {name} по корпусу {summary['run_id']} (P1-09)",
        "",
        f"Вход — {summary['segments']} векторов предложений Sentence-BERT. "
        f"Получено {summary['clusters']} кластеров. Без группы осталось {summary['noise_count']} "
        f"фраз ({summary['noise_fraction']:.2%}). Крупнейшая группа содержит "
        f"{summary['largest_cluster_size']} фраз ({summary['largest_cluster_size'] / summary['segments']:.2%} корпуса).",
        "",
        tuning,
        "",
        f"Silhouette Score — {score_text} по {summary['silhouette_scored_segments']} фразам выборки. "
        f"Сходство пар при повторной проверке — {stable_text} по индексу Жаккара.",
        "",
        "| ID | Размер | Доля всех фраз |",
        "|---:|---:|---:|",
        *[f"| {row['cluster_id']} | {row['size']} | {row['fraction']:.2%} |" for row in biggest],
        "",
        "Таблица показывает до десяти крупнейших кластеров. "
        "[Все размеры](sizes.csv), [примеры и ключевые слова](clusters.jsonl), "
        "[метки фрагментов](assignments.jsonl), [перебор настроек](tuning.csv), "
        "[график подбора](tuning.png) и [метрики](summary.json).",
    ]) + "\n"


def cluster_corpus(
    config: ExperimentConfig, *, run_id: str, algorithm: str, app_id: int | None = None,
) -> tuple[Path, dict]:
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits

        from .cluster_algorithms import (
            fit_dbscan, fit_kmeans, partition_metrics, sample_rows, score_distances, score_labels,
        )
    except ImportError as error:
        raise ValueError("install clustering dependencies with uv sync --locked --extra clustering") from error

    run_id = validate_id(run_id)
    inputs, sources = load_inputs(config, run_id, app_id)
    key, _ = embedding_cache_settings(config, inputs)
    cache = config.data_dir / "embeddings" / "runs" / run_id / key[:16]
    embed_summary = cached_summary(cache, key)
    if embed_summary is None:
        raise ValueError(f"P1-08 cache is missing or invalid at {cache}; run steam-absa embed")
    source = inputs["segments"]
    path = cache / "segments.npy"
    vectors = np.load(path, allow_pickle=False)
    index = read_jsonl(cache / "segments_index.jsonl")
    count = len(source.texts)
    if (vectors.shape != (count, embed_summary["dimension"]) or len(index) != count
            or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
        raise ValueError(f"P1-08 segment matrix or index has an invalid shape or dtype: {path}")

    settings = config.clustering
    tuning_rows, score_rows = sample_rows(count, settings, config.seed)
    if algorithm not in ("kmeans", "dbscan"):
        raise ValueError(f"unknown clustering algorithm: {algorithm}")
    fit_algorithm = fit_kmeans if algorithm == "kmeans" else fit_dbscan
    LOGGER.info("%s: clustering %d Sentence-BERT segment vectors", algorithm, count)
    with threadpool_limits(limits=settings.cpu_threads):
        fit = fit_algorithm(vectors, settings, config.seed, tuning_rows, score_rows)
        score, scored = score_labels(score_distances(vectors, score_rows), fit.labels[score_rows])
        clusters = describe_clusters(vectors, fit.labels, source.texts, index)

    now = datetime.now(UTC)
    summary = {
        "stage": "P1-09", "run_id": run_id, "algorithm": algorithm, "created_at": now.isoformat(),
        "seed": config.seed, "input": {"embedding_cache_key": key, "segments_sha256": sources["segments"],
        "vectors_sha256": embed_summary["file_sha256"]["segments.npy"], "model": embed_summary["settings"]["model"],
        "revision": embed_summary["settings"]["revision"], "dimensions": vectors.shape[1]},
        "features": "l2_normalized_sentence_bert_segment_embeddings",
        "distance": "euclidean",
        "settings": asdict(settings), "parameters": fit.parameters, "selection": fit.selection,
        "segments": count, **partition_metrics(fit.labels), "silhouette": score,
        "silhouette_scored_segments": scored, "tuning_sample": len(tuning_rows), "score_sample": len(score_rows),
        "stability": fit.stability,
        "versions": {"python": platform.python_version(),
                     **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                         for name in ("cluster.py", "cluster_algorithms.py")},
    }
    parent = config.results_dir / "cluster" / run_id / algorithm
    directory = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(directory) as pending:
        write_jsonl(pending / "assignments.jsonl", (
            {**row, "cluster_id": int(label)} for row, label in zip(index, fit.labels, strict=True)
        ))
        write_jsonl(pending / "clusters.jsonl", clusters)
        csv_rows(pending / "sizes.csv", ("cluster_id", "size", "fraction", "is_noise"), clusters)
        csv_rows(pending / "tuning.csv", tuple(fit.tuning[0]), fit.tuning)
        write_jsonl(pending / "score_sample.jsonl", (index[i] for i in score_rows))
        save_tuning_plot(pending / "tuning.png", algorithm, fit)
        (pending / "report.md").write_text(report_text(summary, clusters), encoding="utf-8")
        (pending / "summary.json").write_bytes(json_bytes(summary))
    LOGGER.info("%s: %d clusters, %d noise segments (%.2f%%); results in %s",
                algorithm, summary["clusters"], summary["noise_count"], 100 * summary["noise_fraction"], directory)
    return directory, summary
