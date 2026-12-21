"""Text models for sentence sentiment, aspect detection and cited sentiment."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder

from .aspect_annotations import SegmentLabel
from .config import ExperimentConfig
from .sentiment import ESTIMATOR_SETTINGS, TFIDF_SETTINGS, score_test, tune_model


CLAUSE_BOUNDARIES = re.compile(
    r"[;；]|,(?=\s+)|\s+\b(?:but|however|although|though|yet|whereas|while)\b\s+"
    r"|\s+and\s+(?=(?:i|we|you|the|this|my|love|hate|like|dislike|enjoy)\b)", re.IGNORECASE,
)


def clause_spans(text: str) -> Iterable[tuple[int, int]]:
    start = 0
    spans = []
    for boundary in CLAUSE_BOUNDARIES.finditer(text):
        spans.append((start, boundary.start()))
        start = boundary.end()
    spans.append((start, len(text)))
    for left, right in spans:
        chunk = text[left:right]
        if chunk.strip():
            yield left + len(chunk) - len(chunk.lstrip()), left + len(chunk.rstrip())


@dataclass(frozen=True)
class Clause:
    segment_id: str
    text: str
    topic: str
    start: int
    end: int


def clauses(segments: Iterable[dict], topics: dict[str, dict]) -> list[Clause]:
    parts = []
    for row in segments:
        key, text = row["segment_id"], row["segment_text"]
        topic = topics[key]["cluster_topic"] or ""
        parts.extend(Clause(key, text[left:right], topic, left, right) for left, right in clause_spans(text))
    return parts


def training_mentions(parts: list[Clause], labels: dict[str, SegmentLabel]) -> list[set[str]]:
    indices = {}
    for index, clause in enumerate(parts):
        indices.setdefault(clause.segment_id, []).append(index)
    mentions = [set() for _ in parts]
    for segment_id, group in indices.items():
        for label in labels[segment_id].aspects:
            best = max(group, key=lambda i: min(label.end, parts[i].end) - max(label.start, parts[i].start))
            mentions[best].add(label.aspect)
    return mentions


def text_features(*, category: bool = False) -> TfidfVectorizer | ColumnTransformer:
    tfidf = TfidfVectorizer(**TFIDF_SETTINGS)
    if category:
        return ColumnTransformer([("text", tfidf, 0), ("category", OneHotEncoder(handle_unknown="ignore"), [1])])
    return tfidf


def fit_polarity(train, validation, train_labels: list[str], validation_labels: list[str],
                 config: ExperimentConfig, *, category: bool = False) -> tuple[Pipeline, dict]:
    features = text_features(category=category)
    fitted, trials = tune_model(
        LogisticRegression, features.fit_transform(train), features.transform(validation),
        np.asarray(train_labels), np.asarray(validation_labels), config.sentiment.c_candidates, config.seed,
    )
    return Pipeline([("features", features), ("estimator", fitted.estimator)]), {
        "C": fitted.c, "validation_macro_f1": fitted.validation_macro_f1, "trials": trials,
    }


def ratings(model, features) -> list[tuple[str, float | None]]:
    labels = model.predict(features).tolist()
    if hasattr(model, "predict_proba"):
        return list(zip(labels, model.predict_proba(features).max(axis=1).tolist(), strict=True))
    return [(label, None) for label in labels]


def set_metrics(expected: set[tuple], predicted: set[tuple]) -> dict:
    matched = len(expected & predicted)
    return {
        "expected": len(expected), "predicted": len(predicted), "matched": matched,
        "precision": matched / len(predicted) if predicted else 0.0,
        "recall": matched / len(expected) if expected else 0.0,
        "f1": 2 * matched / (len(expected) + len(predicted)) if expected or predicted else 0.0,
    }


def mention_probabilities(model: Pipeline, parts: list[Clause], count: int) -> np.ndarray:
    values = model.predict_proba(np.array([(part.text, part.topic) for part in parts], dtype=object))
    return values[:, 1:] if count == 1 else values


def mentions_from_probabilities(probabilities: np.ndarray, names: list[str], threshold: float):
    for row, column in zip(*np.nonzero(probabilities >= threshold), strict=True):
        yield int(row), names[column], float(probabilities[row, column])


def fit_mentions(train: list[Clause], validation: list[Clause], labels: dict[str, SegmentLabel],
                 config: ExperimentConfig) -> tuple[Pipeline, list[str], float, list[dict]]:
    encoding = MultiLabelBinarizer()
    answer = encoding.fit_transform(training_mentions(train, labels))
    names = encoding.classes_.tolist()
    if not names:
        raise ValueError("training split has no confirmed aspects")
    expected = {(key, aspect.aspect) for key in {part.segment_id for part in validation}
                for aspect in labels[key].aspects}
    features = text_features(category=True)
    train_features = features.fit_transform(np.array([(part.text, part.topic) for part in train], dtype=object))
    trials = []
    best = None
    for c in config.sentiment.c_candidates:
        estimator = OneVsRestClassifier(LogisticRegression(alpha=1 / c, random_state=config.seed, **ESTIMATOR_SETTINGS))
        model = Pipeline([("features", features), ("estimator", estimator.fit(train_features, answer))])
        probabilities = mention_probabilities(model, validation, len(names))
        for threshold in config.sentiment.aspect_threshold_candidates:
            detected = {(validation[row].segment_id, name) for row, name, _ in
                        mentions_from_probabilities(probabilities, names, threshold)}
            score = set_metrics(expected, detected)
            trial = {"C": c, "threshold": threshold, **score}
            trials.append(trial)
            rank = (score["f1"], score["precision"], -c, threshold)
            if best is None or rank > best[0]:
                best = (rank, model, threshold)
    _, model, threshold = best
    return model, names, threshold, trials


def evaluate_polarity(model: Pipeline, features, expected: list[str]) -> dict:
    return score_test(np.asarray(expected), model.predict(features))
