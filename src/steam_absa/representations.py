"""Compare TF-IDF, Word2Vec and Sentence-BERT with a fixed clustering protocol."""

import json
import logging
import platform
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, read_jsonl, write_bytes, write_jsonl
from .aspect_annotations import fragment_labels
from .audit import NearDuplicates, duplicate_text_key, word_shingles
from .cluster import describe_clusters
from .cluster_algorithms import partition_metrics, partition_stability, score_distances, score_labels
from .collect import validate_id
from .config import ExperimentConfig
from .embed import cached_summary, embedding_cache_settings, load_inputs
from .representation_report import save_report
from .representation_vectors import classical_vectors


LOGGER = logging.getLogger(__name__)
TEST_FRACTION = 0.2
METHODS = ("tfidf", "word2vec", "sentence_bert")


def gold_aspects(config: ExperimentConfig, run_id: str, prediction_run: str | None,
                 segment_hash: str, workbook: Path | None) -> tuple[dict, set, dict | None]:
    if prediction_run is None:
        return {}, set(), None
    path = config.results_dir / "predictions" / run_id / validate_id(prediction_run)
    meta = json.loads((path / "summary.json").read_bytes())
    source = meta["source"]
    if meta["stage"] != "P1-12" or meta["run_id"] != run_id or source["segments_sha256"] != segment_hash:
        raise ValueError("the P1-12 gold aspect sample refers to different fragments")
    annotations = workbook or Path(source["annotations"])
    content = annotations.read_bytes()
    if sha256(content).hexdigest() != source["annotations_sha256"]:
        raise ValueError("the workbook must match the one used in P1-12")
    sample = {row["segment_id"]: row for row in read_checked(
        config.data_dir / "annotations" / run_id / "sample_segments.jsonl", source["sample_segments_sha256"],
    )}
    labels = fragment_labels(content, sample)
    partitions = read_checked(path / "evaluation_segments.jsonl", meta["artifacts_sha256"]["evaluation_segments.jsonl"])
    heldout = [row["segment_id"] for row in partitions if row["split"] == "test"]
    if len(heldout) != len(set(heldout)) or any(key not in labels for key in heldout):
        raise ValueError("P1-12 holdout contains duplicate IDs or unconfirmed fragments")
    single_aspects = {}
    for key in heldout:
        names = {label.aspect for label in labels[key].aspects}
        if len(names) == 1:
            single_aspects[key] = next(iter(names))
    return single_aspects, {review_key(sample[key]) for key in heldout}, {
        "p1_12_run": prediction_run, "workbook_sha256": source["annotations_sha256"],
        "source_test_segments": len(heldout), "source_single_aspect_segments": len(single_aspects),
        "evaluation_segments_sha256": meta["artifacts_sha256"]["evaluation_segments.jsonl"],
    }


def review_test_keys(review_index: list[dict], review_texts: list[str], reserved: set, seed: int) -> set:
    parents = list(range(len(review_index)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    duplicate_index = NearDuplicates()
    exact = {}
    for position, text in enumerate(review_texts):
        normalized = duplicate_text_key(text)
        previous = exact.setdefault(normalized, position)
        if previous != position:
            parents[root(position)] = root(previous)
            continue
        match = duplicate_index.add(str(position), normalized, word_shingles(normalized))
        if match is not None:
            parents[root(position)] = root(int(match["related_review_id"]))
    group_by_key = {review_key(row): root(position) for position, row in enumerate(review_index)}
    if not reserved <= group_by_key.keys():
        raise ValueError("some held-out P1-12 reviews are absent from the source corpus")
    sizes = Counter(group_by_key.values())
    test_groups = {group_by_key[key] for key in reserved}
    target = max(1, round(TEST_FRACTION * len(review_index)))
    count = sum(sizes[group] for group in test_groups)
    for group in np.random.default_rng(seed).permutation(sorted(sizes.keys() - test_groups)):
        if count >= target:
            break
        test_groups.add(int(group))
        count += sizes[group]
    return {key for key, group in group_by_key.items() if group in test_groups}


def common_rows(texts: list[str], lemmas: list[list[str]], train_mask: np.ndarray,
                tfidf_available: np.ndarray, word2vec_available: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    train_plain = {duplicate_text_key(texts[index]) for index in np.flatnonzero(train_mask)}
    train_classical = {tuple(lemmas[index]) for index in np.flatnonzero(train_mask)}
    train, test, exclusions = [], [], []
    for index, (text, words, fitting) in enumerate(zip(texts, lemmas, train_mask, strict=True)):
        issues = []
        if not tfidf_available[index]:
            issues.append("empty_tfidf_vector")
        if not word2vec_available[index]:
            issues.append("empty_word2vec_vector")
        if not fitting and (duplicate_text_key(text) in train_plain or tuple(words) in train_classical):
            issues.append("fragment_duplicate_in_train")
        if issues:
            exclusions.append({"vector_row": index, "split": "train" if fitting else "test", "issues": issues})
        else:
            (train if fitting else test).append(index)
    return np.asarray(train, dtype=np.intp), np.asarray(test, dtype=np.intp), exclusions


def read_kmeans(config: ExperimentConfig, run_id: str, reference: str, source_hash: str,
                cache_key: str) -> tuple[dict, str]:
    algorithm, separator, stamp = reference.partition("/")
    if algorithm != "kmeans" or not separator:
        raise ValueError("--cluster-run must be kmeans/<P1-09 timestamp>")
    path = config.results_dir / "cluster" / run_id / algorithm / validate_id(stamp) / "summary.json"
    content = path.read_bytes()
    meta = json.loads(content)
    if (meta["stage"] != "P1-09" or meta["algorithm"] != "kmeans" or meta["run_id"] != run_id
            or meta["input"]["segments_sha256"] != source_hash or meta["input"]["embedding_cache_key"] != cache_key):
        raise ValueError("P1-09 reference does not match the P1-08 cache and fragments")
    options = {name: meta["parameters"][name] for name in ("n_clusters", "n_init", "algorithm", "max_iter")}
    options["random_state"] = config.seed % (2 ** 32)
    return options, sha256(content).hexdigest()


def compare_representations(config: ExperimentConfig, *, run_id: str, cluster_run: str,
                            prediction_run: str | None = None, workbook: Path | None = None,
                            app_id: int | None = None) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    inputs, source = load_inputs(config, run_id, app_id)
    segment_hash = source["segments"]
    key, _ = embedding_cache_settings(config, inputs)
    cache = config.data_dir / "embeddings" / "runs" / run_id / key[:16]
    embed = cached_summary(cache, key)
    if embed is None or (cache / "segments_index.jsonl").read_bytes() != inputs["segments"].index:
        raise ValueError("P2-08 requires the matching P1-08 segment cache")
    options, reference_hash = read_kmeans(config, run_id, cluster_run, segment_hash, key)
    alternatives = {**options, "random_state": (options["random_state"] + 1) % (2 ** 32)}
    texts = inputs["segments"].texts
    index = read_jsonl(cache / "segments_index.jsonl")
    ids = [row["segment_id"] for row in index]
    bert = np.load(cache / "segments.npy", allow_pickle=False)
    if (len(index) != len(texts) or bert.shape != (len(texts), embed["dimension"]) or bert.dtype != np.float32
            or not np.isfinite(bert).all() or not np.allclose(np.linalg.norm(bert, axis=1), 1.0, atol=1e-5)):
        raise ValueError("P1-08 vectors differ from the expected normalized float32 segment matrix")

    gold, reserved, label_source = gold_aspects(config, run_id, prediction_run, segment_hash, workbook)
    review_index = read_jsonl(cache / "reviews_index.jsonl")
    test_reviews = review_test_keys(review_index, inputs["reviews"].texts, reserved, config.seed)
    train_mask = np.array([review_key(row) not in test_reviews for row in index], dtype=bool)
    cache_root = config.data_dir / "embeddings" / "p2-08" / run_id
    tfidf, word2vec, classical, cache_hit = classical_vectors(
        cache_root, texts, ids, np.flatnonzero(train_mask), segment_hash, config.seed,
    )
    classical_dir = cache_root / classical["cache_key"][:16]
    lemmas = read_checked(classical_dir / "lemmas.jsonl", classical["artifacts_sha256"]["lemmas.jsonl"])
    if ([row["segment_id"] for row in lemmas] != ids or tfidf.shape[0] != len(ids) or word2vec.shape[0] != len(ids)):
        raise ValueError("the classical representation cache does not match the common segment IDs")
    train, test, excluded = common_rows(texts, [row["tokens"] for row in lemmas], train_mask, tfidf.getnnz(axis=1) > 0,
                                        np.linalg.norm(word2vec, axis=1) > 0)
    if len(train) <= options["n_clusters"] or len(test) < 3:
        raise ValueError("too few shared training or held-out fragments for the selected clustering procedure")
    rng = np.random.default_rng(config.seed)
    scoring = rng.permutation(test)[:config.clustering.score_sample_size]
    gold_rows = [row for row in test if ids[row] in gold]
    gold_labels = [gold[ids[row]] for row in gold_rows]
    eligible = np.sort(np.concatenate((train, test)))
    common_index = [index[row] for row in eligible]
    common_texts = [texts[row] for row in eligible]
    LOGGER.info("P2-08 %s: %d train, %d test, %d silhouette, %d gold, K=%d",
                run_id, len(train), len(test), len(scoring), len(gold_rows), options["n_clusters"])

    method_results, assignments, profiles = {}, {}, {}
    vectors_by_method = dict(zip(METHODS, (tfidf, word2vec, bert), strict=True))
    with threadpool_limits(limits=config.clustering.cpu_threads):
        for name, vectors in vectors_by_method.items():
            estimator = KMeans(**options).fit(vectors[train])
            labels = estimator.predict(vectors[eligible])
            heldout = estimator.predict(vectors[test])
            alternative = KMeans(**alternatives).fit(vectors[train]).predict(vectors[scoring])
            sample_labels = estimator.predict(vectors[scoring])
            silhouette, size = score_labels(score_distances(vectors, scoring), sample_labels)
            ari = (float(adjusted_rand_score(gold_labels, estimator.predict(vectors[gold_rows])))
                   if len(gold_rows) >= 2 and len(set(gold_labels)) >= 2 else None)
            stats = partition_metrics(heldout)
            stability = partition_stability(sample_labels, alternative)
            method_results[name] = {
                "features": vectors.shape[1], "silhouette": silhouette, "silhouette_segments": size,
                "gold_ari": ari, "gold_segments": len(gold_rows), **stats, "stability": stability,
            }
            assignments[name] = {row: int(label) for row, label in zip(eligible, labels, strict=True)}
            profiles[name] = describe_clusters(vectors[eligible], labels, common_texts, common_index)
            LOGGER.info("P2-08 %s: silhouette=%s ARI=%s", name, silhouette, ari)

    anchors = []
    for label, _ in Counter(gold_labels).most_common(5):
        row = min((pos for pos in gold_rows if gold[ids[pos]] == label),
                  key=lambda pos: (abs(len(texts[pos]) - 95), ids[pos]))
        anchors.append(row)
    if not anchors:
        anchors = scoring[:5].tolist()
    examples = []
    for row in anchors:
        comparisons = {}
        for name in METHODS:
            cluster = assignments[name][row]
            profile = next(item for item in profiles[name] if item["cluster_id"] == cluster)
            neighbors = [item for item in profile["examples"] if item["segment_id"] != ids[row]][:2]
            comparisons[name] = {"cluster_id": cluster, "keywords": profile["keywords"], "examples": neighbors}
        examples.append({**index[row], "segment_text": texts[row], "gold_aspect": gold.get(ids[row]), "methods": comparisons})

    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-08" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    test_set = set(test)
    summary = {
        "stage": "P2-08", "status": "complete", "run_id": run_id, "app_id": app_id, "seed": config.seed,
        "created_at": now.isoformat(), "procedure": "kmeans_euclidean_on_l2_normalized_vectors",
        "kmeans": options, "clustering_cpu_threads": config.clustering.cpu_threads,
        "stability_seed": alternatives["random_state"], "reference_test_fraction": TEST_FRACTION,
        "source": {"segments_sha256": segment_hash, "p1_09_run": cluster_run, "p1_09_summary_sha256": reference_hash,
                   "p1_08_cache_key": key, "p1_08_vectors_sha256": embed["file_sha256"]["segments.npy"],
                   "sentence_bert_model": embed["settings"]["model"], "sentence_bert_revision": embed["settings"]["revision"],
                   "sentence_bert_versions": embed["versions"],
                   "gold": label_source, "classical_cache_key": classical["cache_key"],
                   "classical_cache_path": str(classical_dir), "classical_cache_hit": cache_hit},
        "classical_settings": classical["settings"], "word2vec_epoch_loss": classical["word2vec_epoch_loss"],
        "sample": {"input_fragments": len(index), "train": len(train), "test": len(test),
                   "train_reviews": len({review_key(index[row]) for row in train}),
                   "test_reviews": len({review_key(index[row]) for row in test}), "scoring": len(scoring),
                   "gold": len(gold_rows), "gold_labels": dict(Counter(gold_labels)), "excluded": len(excluded),
                   "exclusions": dict(Counter(issue for row in excluded for issue in row["issues"]))},
        "methods": method_results,
        "versions": {"python": platform.python_version(), **{package: version(package)
                     for package in ("steam-absa", "scikit-learn", "matplotlib", "numpy", "scipy", "simplemma")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "representations.py", "representation_vectors.py", "representation_report.py", "cluster.py", "cluster_algorithms.py",
        )},
    }
    with publish_directory(directory) as pending:
        write_jsonl(pending / "sample.jsonl", ({**index[row], "split": "test" if row in test_set else "train"}
                                               for row in eligible))
        write_jsonl(pending / "score_sample.jsonl", (index[row] for row in scoring))
        write_jsonl(pending / "gold_sample.jsonl", ({**index[row], "gold_aspect": gold[ids[row]]} for row in gold_rows))
        write_jsonl(pending / "exclusions.jsonl", ({**index[row["vector_row"]], **row} for row in excluded))
        write_jsonl(pending / "examples.jsonl", examples)
        for name in METHODS:
            folder = pending / name
            folder.mkdir()
            write_jsonl(folder / "assignments.jsonl", ({**index[row], "cluster_id": assignments[name][row],
                                                       "split": "test" if row in test_set else "train"} for row in eligible))
            write_jsonl(folder / "clusters.jsonl", profiles[name])
            write_bytes(folder / "summary.json", json_bytes(method_results[name]))
        save_report(pending, summary, examples)
        summary["artifacts_sha256"] = {str(path.relative_to(pending)): file_hash(path)
                                       for path in sorted(pending.rglob("*")) if path.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-08 %s: saved comparison in %s", run_id, directory)
    return directory, summary
