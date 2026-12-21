"""Train P2-02 informativeness models and publish a separate review selection."""

import json
import logging
import platform
import re
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_jsonl
from .audit import NEAR_DUPLICATE_THRESHOLD, NearDuplicates, duplicate_text_key, word_shingles
from .collect import validate_id
from .config import ExperimentConfig, INFORMATIVENESS_CLASSES
from .document_annotations import read_review_sample
from .informativeness_annotations import LABELS
from .informativeness_report import save_report
from .sentiment import TFIDF_SETTINGS, score_test, split_reviews, tune_model


LOGGER = logging.getLogger(__name__)
WORDS = re.compile(TFIDF_SETTINGS["token_pattern"])
SENTENCE_MARKS = re.compile(r"[.!?]+")
CLASS_LABELS = INFORMATIVENESS_CLASSES


def load_inputs(
    config: ExperimentConfig, run_id: str, annotation_run: str, app_id: int | None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    annotation_dir = config.data_dir / "annotations" / run_id
    imported = annotation_dir / "p2-01" / annotation_run
    summary = json.loads((imported / "summary.json").read_bytes())
    sample, sample_summary, sample_hash = read_review_sample(annotation_dir, run_id=run_id)
    if (summary["stage"] != "P2-01" or summary["run_id"] != run_id or summary["candidate_reviews"] != len(sample)
            or summary["source"]["sample_reviews_sha256"] != sample_hash
            or summary["source"]["processed_reviews_sha256"] != sample_summary["input_sha256"]):
        raise ValueError("P2-01 labels do not match the fixed P1-07 sample")
    labels = read_checked(imported / "review_labels.jsonl", summary["review_labels_sha256"])
    if len(labels) != summary["imported_reviews"]:
        raise ValueError("confirmed label count does not match P2-01 summary")

    processed = config.data_dir / "processed" / run_id / "reviews.jsonl"
    corpus = read_checked(processed, sample_summary["input_sha256"])
    corpus_index = {review_key(row): row for row in corpus}
    if len(corpus_index) != len(corpus):
        raise ValueError("duplicate review IDs in the processed corpus")
    if app_id is not None and any(row["app_id"] != app_id for row in corpus):
        raise ValueError(f"{run_id} contains reviews outside App ID {app_id}")

    accepted = []
    exclusions = []
    ids = set()
    exact = {}
    near = NearDuplicates()
    for label in sorted(labels, key=lambda row: row["review_id"]):
        key = review_key(label)
        review_id = key[1]
        original = sample.get(review_id)
        text = corpus_index.get(key, {}).get("review_text_clean")
        if (review_id in ids or original is None or review_key(original) != key
                or not isinstance(text, str) or text != original["review_text_clean"]):
            raise ValueError(f"missing, duplicate or unmatched P2-01 review {key}")
        ids.add(review_id)
        if label["checked"] != "yes" or any(label[field] not in choices for field, choices in LABELS.items()):
            raise ValueError(f"invalid or unconfirmed P2-01 annotation for review {key}")
        identity = {"app_id": key[0], "review_id": review_id}
        normalized = duplicate_text_key(text)
        if not normalized:
            exclusions.append({**identity, "reason": "empty_text"})
            continue
        if normalized in exact:
            exclusions.append({**identity, "reason": "duplicate_text", "related_review_id": exact[normalized]})
            continue
        match = near.add(review_id, normalized, word_shingles(normalized))
        if match is not None:
            exclusions.append({**identity, "reason": "near_duplicate_text", **match})
            continue
        exact[normalized] = review_id
        accepted.append({**identity, "text": text, "informativeness": label["informativeness"]})
    source = {
        "p2_01_run": annotation_run, "review_labels_sha256": summary["review_labels_sha256"],
        "confirmed_reviews": len(labels), "sample_reviews_sha256": sample_hash,
        "processed_reviews_sha256": sample_summary["input_sha256"],
    }
    return corpus, accepted, exclusions, source


def text_structure(texts) -> np.ndarray:
    features = []
    for text in texts:
        words = WORDS.findall(text.casefold())
        features.append((np.log1p(len(words)), np.log1p(len(SENTENCE_MARKS.findall(text))),
                         len(set(words)) / max(1, len(words))))
    return np.asarray(features, dtype=float)


def vectorizer(name: str) -> TfidfVectorizer | FeatureUnion:
    text = TfidfVectorizer(**TFIDF_SETTINGS)
    if name == "tfidf":
        return text
    structure = Pipeline([("counts", FunctionTransformer(text_structure)), ("scale", StandardScaler())])
    return FeatureUnion([("words", text), ("structure", structure)])


def fit_models(texts: np.ndarray, labels: np.ndarray, splits: dict[str, np.ndarray],
               config: ExperimentConfig) -> tuple[Pipeline, str, dict, dict, dict]:
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    training = config.informativeness
    models, validation_scores, trials = {}, {}, {}
    for name in ("tfidf", "tfidf_with_structure"):
        features = vectorizer(name)
        fitted, trials[name] = tune_model(
            LogisticRegression, features.fit_transform(texts[train]), features.transform(texts[validation]),
            labels[train], labels[validation], training.c_candidates, config.seed, classes=CLASS_LABELS,
        )
        models[name] = Pipeline([("features", features), ("classifier", fitted.estimator)])
        validation_scores[name] = {"C": fitted.c, "macro_f1": fitted.validation_macro_f1}
    selected = max(models, key=lambda name: validation_scores[name]["macro_f1"])
    # Test labels enter the evaluation only after choosing the feature set and regularization.
    models["most_frequent"] = DummyClassifier(strategy="most_frequent").fit(texts[train], labels[train])
    metrics = {name: score_test(labels[test], model.predict(texts[test]), classes=CLASS_LABELS)
               for name, model in models.items()}
    return models[selected], selected, validation_scores, trials, metrics


def corpus_predictions(corpus: list[dict], model: Pipeline, split_by_review: dict) -> list[dict]:
    texts = [row["review_text_clean"] for row in corpus if row["review_text_clean"].strip()]
    if not texts:
        raise ValueError("the processed corpus contains no nonempty reviews")
    probabilities = model.predict_proba(texts)
    indices = probabilities.argmax(axis=1)
    ratings = iter(zip(model.classes_[indices].tolist(), probabilities.max(axis=1).tolist(), strict=True))
    predictions = []
    for row in corpus:
        app_id, review_id = review_key(row)
        if row["review_text_clean"].strip():
            label, confidence = next(ratings)
            source = "classifier"
        else:
            label, confidence, source = "low", None, "empty_text_rule"
        predictions.append({"app_id": app_id, "review_id": review_id, "informativeness": label,
                            "confidence": confidence, "prediction_source": source,
                            "split": split_by_review.get((app_id, review_id))})
    return predictions


def select_reviews(predictions: list[dict], classes: tuple[str, ...]) -> list[dict]:
    return [{"app_id": row["app_id"], "review_id": row["review_id"], "included": row["informativeness"] in classes}
            for row in predictions]


def train_informativeness(config: ExperimentConfig, *, run_id: str, annotation_run: str,
                          app_id: int | None = None) -> tuple[Path, dict]:
    run_id, annotation_run = validate_id(run_id), validate_id(annotation_run)
    corpus, annotated, exclusions, source = load_inputs(config, run_id, annotation_run, app_id)
    settings = config.informativeness
    texts = np.array([row["text"] for row in annotated], dtype=object)
    labels = np.array([row["informativeness"] for row in annotated], dtype=str)
    splits = split_reviews(labels, settings, config.seed, classes=CLASS_LABELS)
    split_rows = [{"app_id": annotated[index]["app_id"], "review_id": annotated[index]["review_id"],
                   "informativeness": annotated[index]["informativeness"], "split": name}
                  for name, indices in splits.items() for index in indices]
    split_by_review = {review_key(row): row["split"] for row in split_rows}

    with threadpool_limits(limits=1):
        model, selected, validation, trials, metrics = fit_models(texts, labels, splits, config)
        predictions = corpus_predictions(corpus, model, split_by_review)
    by_id = {review_key(row): row for row in predictions}
    decisions = select_reviews(predictions, settings.included_classes)
    heldout = []
    for row in split_rows:
        if row["split"] != "test":
            continue
        prediction = by_id[review_key(row)]
        heldout.append({**row, "predicted_informativeness": prediction["informativeness"],
                        "confidence": prediction["confidence"], "checked": "yes",
                        "expected_inclusion": row["informativeness"] in settings.included_classes,
                        "included": prediction["informativeness"] in settings.included_classes})
    selected_count = sum(row["included"] for row in decisions)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-02" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-02", "run_id": run_id, "app_id": app_id, "created_at": now.isoformat(), "seed": config.seed,
        "settings": asdict(settings), "source": source, "labels": CLASS_LABELS,
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "features": {"tfidf": TFIDF_SETTINGS, "structure": ["log_word_count", "log_sentence_marks", "unique_word_ratio"]},
        "split_policy": "stratified_unique_review_id",
        "splits": {name: {"reviews": len(indices), "labels": dict(Counter(labels[indices].tolist()))}
                   for name, indices in splits.items()},
        "selected_model": selected, "validation": validation, "validation_trials": trials, "test": metrics,
        "test_selection": {
            "eligible_retained": sum(row["expected_inclusion"] and row["included"] for row in heldout),
            "eligible_excluded": sum(row["expected_inclusion"] and not row["included"] for row in heldout),
            "ineligible_retained": sum(not row["expected_inclusion"] and row["included"] for row in heldout),
            "ineligible_excluded": sum(not row["expected_inclusion"] and not row["included"] for row in heldout),
        },
        "corpus": {"reviews": len(corpus), "included": selected_count, "excluded": len(corpus) - selected_count,
                   "empty_text": sum(row["prediction_source"] == "empty_text_rule" for row in predictions),
                   "classes": dict(Counter(row["informativeness"] for row in predictions))},
        "label_exclusions": dict(Counter(row["reason"] for row in exclusions)),
        "versions": {"python": platform.python_version(), **{name: version(name) for name in (
            "steam-absa", "numpy", "scipy", "scikit-learn", "joblib", "matplotlib", "threadpoolctl",
        )}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "informativeness.py", "informativeness_annotations.py", "informativeness_report.py",
            "sentiment.py", "audit.py", "config.py",
        )},
    }
    with publish_directory(directory) as pending:
        write_jsonl(pending / "splits.jsonl", split_rows)
        write_jsonl(pending / "test_predictions.jsonl", heldout)
        write_jsonl(pending / "predictions.jsonl", predictions)
        write_jsonl(pending / "selection.jsonl", decisions)
        write_jsonl(pending / "exclusions.jsonl", exclusions)
        dump(model, pending / "model.joblib", compress=3)
        save_report(pending, summary)
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        (pending / "summary.json").write_bytes(json_bytes(summary))
    LOGGER.info("P2-02 %s: %s test macro-F1 %.3f, included %d/%d reviews in %s", run_id, selected,
                metrics[selected]["macro_f1"], selected_count, len(corpus), directory)
    return directory, summary
