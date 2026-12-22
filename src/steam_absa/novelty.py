"""Evaluate one-class novelty detectors on held-out, human-labeled aspects."""

import json
import logging
import platform
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, read_jsonl, write_bytes, write_jsonl
from .aspect_annotations import fragment_labels
from .collect import validate_id
from .config import ExperimentConfig
from .embed import cached_summary, embedding_cache_settings, load_inputs
from .novelty_report import save_report


LOGGER = logging.getLogger(__name__)
PARTITIONS = ("train", "validation", "test")
QUANTILES = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.975)
SVM_NU = (0.05, 0.10, 0.20)
SVM_GAMMA = (0.5, 1.0, 2.0)
FOREST_SAMPLES = (64, 128, 256)
FOREST_FEATURES = (0.5, 1.0)
FOREST_TREES = 200


def build_sample(rows: list[dict], min_known_support: int) -> tuple[list[dict], list[dict], dict]:
    """Derive familiarity solely from the training side of an existing split."""
    partitions = {}
    seen = set()
    usable, exclusions = [], []
    counts = Counter()
    for row in rows:
        split = row["split"]
        key = review_key(row)
        ident = row["segment_id"]
        if ident in seen or split not in PARTITIONS or partitions.setdefault(key, split) != split:
            raise ValueError(f"duplicate fragment or review split conflict: {ident}")
        seen.add(ident)
        aspects = {item["aspect"] for item in row["gold_aspects"]}
        if len(aspects) != 1:
            exclusions.append({"segment_id": ident, "split": split,
                               "reason": "multiple_gold_aspects" if aspects else "no_gold_aspect"})
            continue
        aspect = next(iter(aspects))
        usable.append({**row, "gold_aspect": aspect})
        if split == "train":
            counts[aspect] += 1
    known = {aspect for aspect, count in counts.items() if count >= min_known_support}
    defined = [{**row, "gold_rare": row["gold_aspect"] not in known, "used_for_training":
                row["split"] == "train" and row["gold_aspect"] in known} for row in usable]
    return defined, exclusions, {"train_aspect_counts": dict(sorted(counts.items())), "known_aspects": sorted(known)}


def load_novelty_data(config: ExperimentConfig, run_id: str, prediction_run: str,
                      workbook: Path | None, app_id: int | None) -> tuple[list[dict], np.ndarray, dict]:
    inputs, source = load_inputs(config, run_id, app_id)
    key, _ = embedding_cache_settings(config, inputs)
    cache = config.data_dir / "embeddings" / "runs" / run_id / key[:16]
    embedding = cached_summary(cache, key)
    if embedding is None or (cache / "segments_index.jsonl").read_bytes() != inputs["segments"].index:
        raise ValueError("the matching P1-08 cache is required for novelty evaluation")
    vectors = np.load(cache / "segments.npy", mmap_mode="r", allow_pickle=False)
    index = read_jsonl(cache / "segments_index.jsonl", content=inputs["segments"].index)
    by_id = {row["segment_id"]: row for row in index}
    if (len(by_id) != len(inputs["segments"].texts) or vectors.shape != (len(by_id), embedding["dimension"])
            or vectors.dtype != np.float32 or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)):
        raise ValueError("the P1-08 fragment vectors must be finite, aligned and L2-normalized")

    p1_12_path = config.results_dir / "predictions" / run_id / prediction_run
    p1_12 = json.loads((p1_12_path / "summary.json").read_bytes())
    lineage = p1_12["source"]
    if (p1_12["stage"] != "P1-12" or p1_12["run_id"] != run_id or lineage["reviews_sha256"] != source["reviews"]
            or lineage["segments_sha256"] != source["segments"]):
        raise ValueError("the P1-12 evaluation split does not match the P1-08 corpus")
    labels_path = workbook or Path(lineage["annotations"])
    content = labels_path.read_bytes()
    labels_hash = lineage["annotations_sha256"]
    if sha256(content).hexdigest() != labels_hash:
        raise ValueError("the workbook must match the confirmed annotations used in P1-12")
    sample = {row["segment_id"]: row for row in read_checked(
        config.data_dir / "annotations" / run_id / "sample_segments.jsonl", lineage["sample_segments_sha256"],
    )}
    labels = fragment_labels(content, sample)
    split_file = "evaluation_segments.jsonl"
    hashes = p1_12["artifacts_sha256"]
    partitions = read_checked(p1_12_path / split_file, hashes[split_file])
    target_ids = {row["segment_id"] for row in partitions}
    documents_run = validate_id(lineage["p1_11_run"])
    review_partitions = read_checked(config.results_dir / "sentiment" / run_id / documents_run / "splits.jsonl",
                                     lineage["p1_11_splits_sha256"])
    review_split = {review_key(row): row["split"] for row in review_partitions}
    if (len(review_split) != len(review_partitions) or not target_ids <= labels.keys()
            or len(target_ids) != len(partitions) or not target_ids <= by_id.keys()
            or any(review_split.get(review_key(sample[row["segment_id"]])) != row["split"] for row in partitions)):
        raise ValueError("P1-11 and P1-12 do not provide a consistent checked review split")

    texts = {review_key(row): row["review_text"] for row in read_checked(
        config.data_dir / "processed" / run_id / "reviews.jsonl", source["reviews"],
    )}
    predictions = {}
    for row in read_checked(p1_12_path / "segments.jsonl", hashes["segments.jsonl"]):
        ident = row["segment_id"]
        if ident not in target_ids:
            continue
        original = texts[review_key(row)]
        start, end = row["evidence_start_char"], row["evidence_end_char"]
        index_row = by_id[ident]
        if (ident in predictions or review_key(row) != review_key(index_row)
                or not 0 <= start < end <= len(original) or original[start:end] != row["evidence"]
                or sample[ident]["segment_text"] != inputs["segments"].texts[index_row["vector_row"]]
                or row["split"] != review_split[review_key(row)]):
            raise ValueError(f"P1-12 evidence or embedding alignment differs for {ident}")
        predictions[ident] = row
    if predictions.keys() != target_ids:
        raise ValueError("some confirmed fragments have no saved source evidence")
    rows = []
    for partition in partitions:
        ident = partition["segment_id"]
        row = predictions[ident]
        rows.append({
            **by_id[ident], "split": partition["split"],
            "evidence": row["evidence"], "evidence_start_char": row["evidence_start_char"],
            "evidence_end_char": row["evidence_end_char"],
            "p1_10_topic": row["cluster_topic"] if row["cluster_status"] == "accepted" else None,
            "gold_aspects": [{"aspect": item.aspect, "evidence_clean": item.evidence} for item in labels[ident].aspects],
        })
    provenance = {
        "p1_08_cache_key": key, "sentence_bert_model": embedding["settings"]["model"],
        "sentence_bert_revision": embedding["settings"]["revision"], "sentence_bert_versions": embedding["versions"],
        "p1_08_segments_sha256": embedding["file_sha256"]["segments.npy"],
        "p1_06_fragments_sha256": source["segments"], "processed_reviews_sha256": source["reviews"],
        "p1_10_review": lineage["cluster"], "p1_11_run": documents_run,
        "p1_11_splits_sha256": lineage["p1_11_splits_sha256"],
        "p1_12_run": prediction_run, "p1_12_split_sha256": hashes[split_file],
        "p1_12_evidence_sha256": hashes["segments.jsonl"], "p1_07_annotations_sha256": labels_hash,
    }
    return rows, vectors, provenance


def novelty_metrics(expected: np.ndarray, predicted: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, labels=(False, True), average=None, zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=(False, True))
    tn, fp, fn, tp = map(int, matrix.ravel())
    return {"precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]),
            "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=matrix.sum(axis=1))),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def estimators(name: str, count: int, seed: int) -> Iterator[tuple[OneClassSVM | IsolationForest, dict]]:
    if name == "one_class_svm":
        for nu in SVM_NU:
            for gamma in SVM_GAMMA:
                options = {"kernel": "rbf", "nu": nu, "gamma": gamma}
                yield OneClassSVM(**options), options
    elif name == "isolation_forest":
        for samples in sorted({min(size, count) for size in FOREST_SAMPLES}):
            for features in FOREST_FEATURES:
                options = {"n_estimators": FOREST_TREES, "max_samples": samples, "max_features": features,
                           "contamination": "auto", "random_state": seed % (2 ** 32), "n_jobs": 1}
                yield IsolationForest(**options), options
    else:
        raise ValueError(f"unknown novelty detector {name!r}")


def select_detector(name: str, train: np.ndarray, validation: np.ndarray,
                    expected: np.ndarray, seed: int) -> tuple[OneClassSVM | IsolationForest, dict, list[dict]]:
    best_rank = None
    trials = []
    for estimator, options in estimators(name, len(train), seed):
        estimator.fit(train)
        train_scores = -estimator.score_samples(train)
        validation_scores = -estimator.score_samples(validation)
        thresholds = np.quantile(train_scores, QUANTILES)
        for quantile, threshold in zip(QUANTILES, thresholds, strict=True):
            metrics = novelty_metrics(expected, validation_scores >= threshold)
            trial = {"parameters": options, "train_score_quantile": quantile, "threshold": float(threshold),
                     "validation": metrics}
            trials.append(trial)
            rank = (metrics["f1"], metrics["precision"], metrics["recall"], quantile)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                chosen, chosen_trial = estimator, trial
    return chosen, chosen_trial, trials


def evaluate_novelty(config: ExperimentConfig, *, run_id: str, prediction_run: str,
                     workbook: Path | None = None, app_id: int | None = None) -> tuple[Path, dict]:
    run_id, prediction_run = map(validate_id, (run_id, prediction_run))
    candidates, vectors, provenance = load_novelty_data(config, run_id, prediction_run, workbook, app_id)
    support = config.novelty_min_known_support
    rows, exclusions, definition = build_sample(candidates, support)
    train = [row for row in rows if row["used_for_training"]]
    validation, test = ([row for row in rows if row["split"] == key] for key in ("validation", "test"))
    if len(train) < 2 or any({row["gold_rare"] for row in part} != {False, True} for part in (validation, test)):
        raise ValueError("novelty evaluation requires known training data and both classes in validation and test")
    train_vectors = vectors[[row["vector_row"] for row in train]]
    val_vectors = vectors[[row["vector_row"] for row in validation]]
    test_vectors = vectors[[row["vector_row"] for row in test]]
    val_gold = np.asarray([row["gold_rare"] for row in validation], dtype=bool)
    test_gold = np.asarray([row["gold_rare"] for row in test], dtype=bool)
    LOGGER.info("P2-09 %s: %d known train, validation %d (%d rare), test %d (%d rare)",
                run_id, len(train), len(validation), sum(val_gold), len(test), sum(test_gold))

    methods = ("one_class_svm", "isolation_forest")
    fitted, scores, decisions, grids, results = {}, {}, {}, {}, {}
    with threadpool_limits(limits=config.clustering.cpu_threads):
        for name in methods:
            fitted[name], choice, grids[name] = select_detector(name, train_vectors, val_vectors, val_gold, config.seed)
            scores[name] = -fitted[name].score_samples(test_vectors)
            decisions[name] = scores[name] >= choice["threshold"]
            results[name] = {**choice, "test": {
                **novelty_metrics(test_gold, decisions[name]), "average_precision": float(average_precision_score(test_gold, scores[name])),
            }}
    predictions = [
        {**row, "detectors": {name: {"anomaly_score": float(scores[name][index]), "predicted_rare": bool(decisions[name][index])}
                               for name in methods}}
        for index, row in enumerate(test)
    ]
    coverage = []
    for aspect in sorted({row["gold_aspect"] for row in rows if row["gold_rare"]}):
        test_items = [row for row in predictions if row["gold_aspect"] == aspect]
        coverage.append({"aspect": aspect, **{part: sum(row["gold_aspect"] == aspect and row["split"] == part for row in rows)
                                            for part in PARTITIONS},
                         **{name: sum(row["detectors"][name]["predicted_rare"] for row in test_items) for name in methods}})
    sizes = {key: {"known": sum(row["split"] == key and not row["gold_rare"] for row in rows),
                   "rare": sum(row["split"] == key and row["gold_rare"] for row in rows),
                   "reviews": len({review_key(row) for row in rows if row["split"] == key})} for key in PARTITIONS}
    sizes["train"]["used_for_fitting"] = len(train)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-09" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-09", "status": "complete", "run_id": run_id, "app_id": app_id, "created_at": now.isoformat(),
        "seed": config.seed, "source": provenance, "min_known_train_support": support,
        "definition": definition, "splits": sizes, "excluded": dict(Counter(row["reason"] for row in exclusions)),
        "settings": {"threshold_quantiles": QUANTILES, "cpu_threads": config.clustering.cpu_threads,
                     "selection_metric": "validation_f1_rare_first", "test_prevalence": float(test_gold.mean())},
        "methods": results, "rare_aspects": coverage,
        "versions": {"python": platform.python_version(), **{item: version(item)
                     for item in ("steam-absa", "scikit-learn", "numpy", "matplotlib", "joblib", "openpyxl")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("novelty.py", "novelty_report.py", "aspect_annotations.py", "embed.py")},
    }
    with publish_directory(directory) as pending:
        write_jsonl(pending / "sample.jsonl", rows)
        write_jsonl(pending / "exclusions.jsonl", exclusions)
        write_jsonl(pending / "test_predictions.jsonl", predictions)
        for name in methods:
            folder = pending / name
            folder.mkdir()
            joblib.dump(fitted[name], folder / "model.joblib", compress=3)
            write_jsonl(folder / "validation_trials.jsonl", grids[name])
            write_bytes(folder / "summary.json", json_bytes(results[name]))
        save_report(pending, summary, predictions)
        summary["artifacts_sha256"] = {str(path.relative_to(pending)): file_hash(path)
                                       for path in sorted(pending.rglob("*")) if path.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-09 %s: test F1 SVM=%.3f, Isolation Forest=%.3f, %s", run_id,
                results["one_class_svm"]["test"]["f1"], results["isolation_forest"]["test"]["f1"], directory)
    return directory, summary
