"""Train and evaluate P1-11 document sentiment classifiers."""

import logging
import platform
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .artifacts import file_hash, json_bytes, publish_directory, read_jsonl, write_jsonl
from .audit import NEAR_DUPLICATE_THRESHOLD
from .collect import validate_id
from .config import ExperimentConfig, InformativenessConfig, SentimentConfig
from .document_annotations import DOCUMENT_LABELS, LabeledReview, load_document_annotations
from .embed import cached_summary, embedding_cache_settings, load_inputs
from .sentiment_report import save_report


LOGGER = logging.getLogger(__name__)
TFIDF_SETTINGS = {"ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+(?:['’]\w+)*\b"}
ESTIMATOR_SETTINGS = {"class_weight": "balanced", "max_iter": 2000}


@dataclass(frozen=True)
class TunedModel:
    estimator: LogisticRegression | LinearSVC
    c: float
    validation_macro_f1: float


def split_reviews(labels: np.ndarray, settings: SentimentConfig | InformativenessConfig, seed: int,
                  *, classes: tuple[str, ...] = DOCUMENT_LABELS) -> dict[str, np.ndarray]:
    develop, test = train_test_split(np.arange(len(labels)), test_size=settings.test_fraction,
                                    random_state=seed, stratify=labels)
    train, validation = train_test_split(
        develop, test_size=settings.validation_fraction / (1 - settings.test_fraction),
        random_state=seed, stratify=labels[develop],
    )
    splits = {"train": np.sort(train), "validation": np.sort(validation), "test": np.sort(test)}
    if any(set(labels[indices]) != set(classes) for indices in splits.values()):
        raise ValueError(f"each split needs confirmed examples of {', '.join(classes)}")
    return splits


def review_vectors(
    config: ExperimentConfig, run_id: str, reviews: list[LabeledReview], source_hash: str,
) -> tuple[np.ndarray | None, dict]:
    if not config.embedding_model_revision:
        return None, {"reason": "embedding_model_revision_missing"}
    try:
        inputs, source = load_inputs(config, run_id, None)
    except FileNotFoundError:
        return None, {"reason": "p1_06_inputs_missing"}
    if source["reviews"] != source_hash:
        raise ValueError("the P1-07 sample and P1-08 cache refer to different processed reviews")
    key, settings = embedding_cache_settings(config, inputs)
    cache = config.data_dir / "embeddings" / "runs" / run_id / key[:16]
    metadata = {"model": settings["model"], "revision": settings["revision"], "cache_key": key}
    summary = cached_summary(cache, key)
    if summary is None:
        return None, {**metadata, "reason": "cache_missing_or_invalid"}
    path = cache / "reviews.npy"
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    index = read_jsonl(cache / "reviews_index.jsonl")
    if matrix.shape != (len(index), summary["dimension"]) or matrix.dtype != np.float32:
        raise ValueError(f"invalid P1-08 review matrix: {path}")
    by_id = {(row["app_id"], row["review_id"]): row for row in index}
    positions = []
    for review in reviews:
        row = by_id.get((review.app_id, review.review_id))
        if row is None:
            return None, {**metadata, "reason": "review_vector_missing", "review_id": review.review_id}
        if row["text_sha256"] != sha256(review.text.encode()).hexdigest():
            raise ValueError(f"the P1-08 vector belongs to a different text: {review.review_id}")
        positions.append(row["vector_row"])
    vectors = matrix[positions]
    if not np.isfinite(vectors).all():
        raise ValueError(f"non-finite P1-08 review vectors: {path}")
    return vectors, {
        **metadata, "vectors_sha256": summary["file_sha256"][path.name],
        "index_sha256": summary["file_sha256"]["reviews_index.jsonl"],
        "embedding_versions": summary["versions"], "max_tokens": summary["max_tokens"],
    }


def tune_model(
    estimator_type: type[LogisticRegression] | type[LinearSVC], train, validation,
    train_labels: np.ndarray, validation_labels: np.ndarray, candidates: tuple[float, ...], seed: int,
    *, classes: tuple[str, ...] = DOCUMENT_LABELS,
) -> tuple[TunedModel, list[dict]]:
    fits = []
    trials = []
    for c in candidates:
        regularization = {"alpha": 1 / c} if estimator_type is LogisticRegression else {"C": c}
        estimator = estimator_type(random_state=seed, **regularization, **ESTIMATOR_SETTINGS)
        estimator.fit(train, train_labels)
        score = float(f1_score(validation_labels, estimator.predict(validation),
                               labels=classes, average="macro", zero_division=0))
        fits.append(TunedModel(estimator, c, score))
        trials.append({"C": c, "validation_macro_f1": score})
    return max(fits, key=lambda fit: (fit.validation_macro_f1, -fit.c)), trials


def score_test(expected: np.ndarray, predicted: np.ndarray, *, classes: tuple[str, ...] = DOCUMENT_LABELS) -> dict:
    report = classification_report(expected, predicted, labels=classes,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": report["macro avg"]["f1-score"], "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {label: report[label] for label in classes},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=classes).tolist(),
    }


def train_document_sentiment(
    config: ExperimentConfig, *, run_id: str, workbook: Path, app_id: int | None = None,
) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    reviews, exclusions, source = load_document_annotations(
        config.data_dir / "annotations" / run_id, workbook, run_id=run_id,
    )
    if app_id is not None and any(review.app_id != app_id for review in reviews):
        raise ValueError(f"the P1-07 sample includes confirmed reviews outside App ID {app_id}")
    texts = np.array([review.text for review in reviews], dtype=object)
    labels = np.array([review.sentiment for review in reviews], dtype=str)
    settings = config.sentiment
    splits = split_reviews(labels, settings, config.seed)
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    split_summary = {
        name: {"reviews": len(rows), "labels": dict(Counter(labels[rows]))} for name, rows in splits.items()
    }
    LOGGER.info("P1-11 %s: %d confirmed reviews used, %d excluded, train/validation/test: %s",
                run_id, len(reviews), len(exclusions), [len(train), len(validation), len(test)])

    with threadpool_limits(limits=1):
        vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
        train_features = vectorizer.fit_transform(texts[train])
        validation_features = vectorizer.transform(texts[validation])
        fits = {}
        tuning = {}
        for name, estimator_type in (("logistic_regression", LogisticRegression), ("linear_svm", LinearSVC)):
            fits[name], tuning[name] = tune_model(
                estimator_type, train_features, validation_features, labels[train], labels[validation],
                settings.c_candidates, config.seed,
            )
        selected = max(fits, key=lambda name: fits[name].validation_macro_f1)
        models = {name: Pipeline([("tfidf", vectorizer), ("estimator", fit.estimator)])
                  for name, fit in fits.items()}
        vectors, embedding_info = review_vectors(config, run_id, reviews, source["processed_reviews_sha256"])
        bert_name = "sentence_bert_logistic_regression"
        bert = {"status": "unavailable", "min_macro_f1_gain": settings.bert_min_macro_f1_gain,
                "classical_baseline": selected, "embedding": embedding_info}
        if vectors is not None:
            candidate, tuning[bert_name] = tune_model(
                LogisticRegression, vectors[train], vectors[validation], labels[train], labels[validation],
                settings.c_candidates, config.seed,
            )
            gain = candidate.validation_macro_f1 - fits[selected].validation_macro_f1
            accepted = gain >= settings.bert_min_macro_f1_gain
            bert.update(status="accepted" if accepted else "rejected", validation_macro_f1_gain=gain,
                        validation_macro_f1=candidate.validation_macro_f1, C=candidate.c)
            if accepted:
                selected = bert_name
                models[bert_name] = candidate.estimator
                fits[bert_name] = candidate
        else:
            LOGGER.warning("P1-11 Sentence-BERT comparison unavailable: %s", embedding_info["reason"])

        # The held-out labels enter metrics only after all selection is finished.
        predictions = {
            name: model.predict(vectors[test] if name == bert_name else texts[test])
            for name, model in models.items()
        }
        metrics = {
            name: {"C": fits[name].c, "validation_macro_f1": fits[name].validation_macro_f1,
                   "test": score_test(labels[test], predicted)}
            for name, predicted in predictions.items()
        }

    now = datetime.now(UTC)
    summary = {
        "stage": "P1-11", "run_id": run_id, "created_at": now.isoformat(), "seed": config.seed,
        "settings": asdict(settings), "source": source, "labels": DOCUMENT_LABELS, "splits": split_summary,
        "split_policy": "stratified_unique_review_id", "deduplication": {
            "exact": "nfkc_casefold_whitespace", "near": "p1_04_word_shingle_jaccard",
            "near_threshold": NEAR_DUPLICATE_THRESHOLD,
        },
        "features": {"tfidf": TFIDF_SETTINGS, "sentence_bert": "frozen_p1_08_review_embeddings"},
        "estimator_settings": ESTIMATOR_SETTINGS, "exclusions": dict(Counter(row["reason"] for row in exclusions)),
        "versions": {"python": platform.python_version(), **{
            package: version(package) for package in (
                "steam-absa", "numpy", "scipy", "scikit-learn", "joblib", "openpyxl", "matplotlib", "threadpoolctl",
            )
        }},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "audit.py", "cli.py", "config.py", "document_annotations.py", "embed.py", "sentiment.py", "sentiment_report.py",
        )},
        "models": metrics, "selected_model": selected, "bert": bert, "validation_trials": tuning,
    }
    parent = config.results_dir / "sentiment" / run_id
    directory = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(directory) as pending:
        write_jsonl(pending / "splits.jsonl", (
            {"app_id": reviews[index].app_id, "review_id": reviews[index].review_id,
             "document_sentiment": reviews[index].sentiment, "split": name}
            for name, indices in splits.items() for index in indices
        ))
        write_jsonl(pending / "test_predictions.jsonl", (
            {"app_id": reviews[index].app_id, "review_id": reviews[index].review_id,
             "document_sentiment": reviews[index].sentiment,
             "predictions": {name: str(predicted[position]) for name, predicted in predictions.items()}}
            for position, index in enumerate(test)
        ))
        write_jsonl(pending / "exclusions.jsonl", exclusions)
        for name, model in models.items():
            filename = f"{name}.joblib"
            dump(model, pending / filename, compress=3)
            metrics[name]["artifact"] = filename
            metrics[name]["artifact_sha256"] = file_hash(pending / filename)
            estimator = fits[name].estimator
            metrics[name]["estimator"] = type(estimator).__name__
            metrics[name]["estimator_parameters"] = estimator.get_params()
        save_report(pending, summary)
        (pending / "summary.json").write_bytes(json_bytes(summary))
    LOGGER.info("P1-11 selected %s, test macro-F1 %.3f, BERT %s; results in %s",
                selected, metrics[selected]["test"]["macro_f1"], bert["status"], directory)
    return directory, summary
