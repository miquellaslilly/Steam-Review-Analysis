"""Run P1-12 and publish predictions linked to the original review text."""

import json
import logging
import platform
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import dump, load
from threadpoolctl import threadpool_limits

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, read_jsonl, write_jsonl
from .aspect_annotations import SegmentLabel, fragment_labels
from .aspect_review import ReviewConflict, load_review_runs
from .audit import duplicate_text_key
from .collect import validate_id
from .config import ExperimentConfig
from .document_annotations import DOCUMENT_LABELS, LabeledReview
from .evidence import ReviewText
from .fragment_models import (
    Clause, clauses, evaluate_polarity, fit_mentions, fit_polarity, mention_probabilities,
    mentions_from_probabilities, ratings, set_metrics,
)
from .fragment_report import save_fragment_report
from .sentiment import review_vectors, score_test


LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Finding:
    clause: Clause
    aspect: str
    aspect_confidence: float
    sentiment: str
    confidence: float | None


def load_topics(config: ExperimentConfig, run_id: str, selection: str, segments: dict[str, dict],
                source_hash: str) -> tuple[dict[str, dict], dict]:
    selected = load_review_runs(config.results_dir, run_id).get(selection)
    if selected is None:
        raise ValueError(f"unknown P1-09 run: {selection}")
    if selected.summary["input"]["segments_sha256"] != source_hash:
        raise ValueError("P1-09 assignments refer to different P1-06 fragments")
    try:
        decisions = selected.state()
    except ReviewConflict as error:
        raise ValueError(str(error)) from error
    assignments = config.results_dir / "cluster" / run_id / selected.algorithm / selected.experiment / "assignments.jsonl"
    body = assignments.read_bytes()
    topics = {}
    sizes = Counter()
    for row in read_jsonl(assignments, content=body):
        key, cluster_id = row["segment_id"], row["cluster_id"]
        source = segments.get(key)
        if (source is None or key in topics or review_key(row) != review_key(source)
                or row["text_sha256"] != sha256(source["segment_text"].encode()).hexdigest()
                or (cluster_id not in selected.clusters and cluster_id != -1)):
            raise ValueError(f"invalid P1-09 assignment for {key}")
        sizes[cluster_id] += 1
        decision = decisions.get(str(cluster_id), {})
        name = decision.get("accepted_name") if decision.get("checked") == "yes" and decision.get("status") == "accepted" else None
        topics[key] = {"cluster_id": cluster_id, "cluster_topic": name,
                       "cluster_status": "noise" if cluster_id == -1 else decision.get("status", "pending")}
    if (topics.keys() != segments.keys() or sizes[-1] != selected.summary["noise_count"]
            or any(sizes[key] != cluster["size"] for key, cluster in selected.clusters.items())):
        raise ValueError("P1-09 assignments have missing fragments or inconsistent counts")
    return topics, {
        "run": selection, "clusters_sha256": selected.source_sha256, "assignments_sha256": sha256(body).hexdigest(),
        "decisions_sha256": sha256(json_bytes(decisions)).hexdigest(), "named_clusters": sum(
            bool(row.get("accepted_name")) and row.get("status") == "accepted" and row.get("checked") == "yes"
            for row in decisions.values()
        ),
    }


def split_fragment_labels(sample: dict[str, dict], labels: dict[str, SegmentLabel],
                          review_splits: dict[tuple[int, str], str]) -> tuple[dict[str, list[dict]], list[dict]]:
    partitions = {key: [] for key in SPLITS}
    exclusions = []
    prior_texts = set()
    for split in SPLITS:
        current_texts = set()
        for key, segment in sample.items():
            if review_splits.get(review_key(segment)) != split or key not in labels:
                continue
            fragments = {duplicate_text_key(segment["segment_text"])}
            fragments.update(duplicate_text_key(item.evidence) for item in labels[key].aspects)
            if not prior_texts.isdisjoint(fragments):
                exclusions.append({"segment_id": key, "split": split, "reason": "text_seen_in_earlier_split"})
                continue
            current_texts.update(fragments)
            partitions[split].append(segment)
        prior_texts.update(current_texts)
    for key, segment in sample.items():
        if key not in labels or review_key(segment) not in review_splits:
            reason = "not_checked" if key not in labels else "review_outside_p1_11_split"
            exclusions.append({"segment_id": key, "reason": reason})
    return partitions, exclusions


def review_ratings(config: ExperimentConfig, run_id: str, reviews: list[dict], directory: Path,
                   prior: dict, source_hash: str) -> dict:
    model_info = prior["models"][prior["selected_model"]]
    artifact = directory / model_info["artifact"]
    if file_hash(artifact) != model_info["artifact_sha256"]:
        raise ValueError("P1-11 model checksum does not match its summary")
    model = load(artifact)
    nonempty = [row for row in reviews if row["review_text_clean"]]
    features = [row["review_text_clean"] for row in nonempty]
    if prior["selected_model"] == "sentence_bert_logistic_regression":
        features, provenance = review_vectors(config, run_id, [
            LabeledReview(row["app_id"], row["review_id"], row["review_text_clean"], "") for row in nonempty
        ], source_hash)
        if features is None or provenance["cache_key"] != prior["bert"]["embedding"]["cache_key"]:
            raise ValueError("P1-11 selected Sentence-BERT and needs its original P1-08 cache")
    return dict(zip(map(review_key, nonempty), ratings(model, features), strict=True))


def aspects_for_parts(model, names: list[str], threshold: float, polarity, parts: list[Clause]) -> dict[str, list[Finding]]:
    by_segment = defaultdict(list)
    if not parts:
        return by_segment
    probabilities = mention_probabilities(model, parts, len(names))
    matches = list(mentions_from_probabilities(probabilities, names, threshold))
    if not matches:
        return by_segment
    features = np.array([(parts[index].text, name) for index, name, _ in matches], dtype=object)
    for (index, name, aspect_confidence), (label, confidence) in zip(matches, ratings(polarity, features), strict=True):
        part = parts[index]
        by_segment[part.segment_id].append(Finding(part, name, aspect_confidence, label, confidence))
    return by_segment


def prediction_rows(reviews: list[dict], segments: list[dict], topics: dict[str, dict],
                    document: dict, sentence: dict, findings: dict[str, list[Finding]], review_splits: dict):
    review_segments = defaultdict(list)
    for row in segments:
        review_segments[review_key(row)].append(row)
    for review in reviews:
        key = review_key(review)
        text = ReviewText(review)
        sentiment, confidence = document.get(key, (None, None))
        common = {"app_id": key[0], "review_id": key[1], "recommended": review["recommended"],
                  "document_sentiment": sentiment, "document_confidence": confidence, "split": review_splits.get(key)}
        for row in review_segments[key]:
            segment_id = row["segment_id"]
            start, end = text.sentence_span(row)
            segment_sentiment, segment_confidence = sentence[segment_id]
            aspects = [{
                "aspect": finding.aspect, "aspect_sentiment": finding.sentiment,
                "aspect_confidence": finding.aspect_confidence, "aspect_sentiment_confidence": finding.confidence,
                **text.quote(start + finding.clause.start, start + finding.clause.end),
            } for finding in findings.get(segment_id, ())]
            yield {
                **common, "segment_id": segment_id, "segment_number": row["segment_number"],
                "segment_text": row["segment_text"], "raw_page": row["raw_page"], "raw_index": row["raw_index"],
                "segment_sentiment": segment_sentiment, "segment_confidence": segment_confidence,
                **topics[segment_id], **text.quote(start, end), "aspects": aspects,
            }


def review_rows(reviews: list[dict], ratings_by_review: dict, polarity_by_review: dict):
    for review in reviews:
        key = review_key(review)
        sentiment, confidence = ratings_by_review.get(key, (None, None))
        polarities = polarity_by_review.get(key, set())
        yield {"app_id": key[0], "review_id": key[1], "recommended": review["recommended"],
               "document_sentiment": sentiment, "document_confidence": confidence,
               "aspect_sentiments": sorted(polarities), "mixed_aspect_sentiment": {"positive", "negative"} <= polarities}


def aspect_inputs(rows: list[dict], labels: dict[str, SegmentLabel]) -> tuple[np.ndarray, list[str]]:
    aspects = [aspect for row in rows for aspect in labels[row["segment_id"]].aspects]
    return np.array([(item.evidence, item.aspect) for item in aspects], dtype=object), [item.sentiment for item in aspects]


def review_split_map(rows: list[dict], known_reviews: set[tuple[int, str]], prior: dict) -> dict[tuple[int, str], str]:
    splits = {review_key(row): row["split"] for row in rows}
    expected = Counter({name: prior["splits"][name]["reviews"] for name in SPLITS})
    if (len({row["review_id"] for row in rows}) != len(rows) or not splits.keys() <= known_reviews
            or Counter(splits.values()) != expected):
        raise ValueError("invalid or inconsistent P1-11 review split")
    return splits


def score_fragments(config: ExperimentConfig, *, run_id: str, workbook: Path, document_run: str,
                    cluster_run: str, app_id: int | None = None) -> tuple[Path, dict]:
    run_id, document_run = validate_id(run_id), validate_id(document_run)
    prior_dir = config.results_dir / "sentiment" / run_id / document_run
    prior = json.loads((prior_dir / "summary.json").read_bytes())
    source = json.loads((config.results_dir / "segment" / run_id / "summary.json").read_bytes())
    processed = config.data_dir / "processed" / run_id
    reviews = read_checked(processed / "reviews.jsonl", source["input_sha256"])
    segments = read_checked(processed / "segments.jsonl", source["segments_sha256"])
    by_segment = {row["segment_id"]: row for row in segments}
    if (prior["stage"] != "P1-11" or prior["run_id"] != run_id or source["run_id"] != run_id
            or prior["source"]["processed_reviews_sha256"] != source["input_sha256"]
            or len(by_segment) != source["segments"] or len(by_segment) != len(segments)
            or len(reviews) != source["reviews"]):
        raise ValueError("P1-06 and P1-11 inputs refer to different corpus snapshots")
    if app_id is not None and any(row["app_id"] != app_id for row in reviews):
        raise ValueError(f"{run_id} contains reviews outside App ID {app_id}")
    keys = {review_key(row) for row in reviews}
    if len(keys) != len(reviews) or any(review_key(row) not in keys for row in segments):
        raise ValueError("P1-06 has duplicate reviews or fragments with a missing review")
    split_file = prior_dir / "splits.jsonl"
    split_body = split_file.read_bytes()
    review_splits = review_split_map(read_jsonl(split_file, content=split_body), keys, prior)
    sample_dir = config.data_dir / "annotations" / run_id
    sample_meta = json.loads((sample_dir / "sample_summary.json").read_bytes())
    sample_file = sample_dir / "sample_segments.jsonl"
    sample_body = sample_file.read_bytes()
    sample = {row["segment_id"]: row for row in read_jsonl(sample_file, content=sample_body)}
    if (sample_meta["run_id"] != run_id or sample_meta["segments_sha256"] != source["segments_sha256"]
            or len(sample) != sample_meta["segments"] or any(by_segment.get(key) != row for key, row in sample.items())):
        raise ValueError("invalid P1-07 sample for the selected corpus")
    book = workbook.read_bytes()
    labels = fragment_labels(book, sample)
    partitions, exclusions = split_fragment_labels(sample, labels, review_splits)
    train, validation, test = (partitions[split] for split in SPLITS)
    topics, cluster_metadata = load_topics(config, run_id, cluster_run, by_segment, source["segments_sha256"])
    if any(not rows for rows in partitions.values()):
        raise ValueError("each review split needs confirmed fragment labels")
    sentence_inputs = {name: [row["segment_text"] for row in rows] for name, rows in partitions.items()}
    sentence_labels = {name: [labels[row["segment_id"]].sentiment for row in rows] for name, rows in partitions.items()}
    train_aspects, train_polarity = aspect_inputs(train, labels)
    validation_aspects, validation_polarity = aspect_inputs(validation, labels)
    test_aspects, test_polarity = aspect_inputs(test, labels)
    if not all((train_polarity, validation_polarity, test_polarity)):
        raise ValueError("each review split needs confirmed aspect ratings")
    LOGGER.info("P1-12 %s: %d labeled sentences, train/validation/test %s, %d excluded from metrics and training",
                run_id, len(labels), [len(train), len(validation), len(test)], len(exclusions))

    with threadpool_limits(limits=1):
        sentence_model, sentence_tuning = fit_polarity(
            sentence_inputs["train"], sentence_inputs["validation"], sentence_labels["train"],
            sentence_labels["validation"], config,
        )
        detector, aspect_names, threshold, detector_tuning = fit_mentions(
            clauses(train, topics), clauses(validation, topics), labels, config,
        )
        polarity, aspect_tuning = fit_polarity(train_aspects, validation_aspects, train_polarity,
                                               validation_polarity, config, category=True)
        review_predictions = review_ratings(config, run_id, reviews, prior_dir, prior, source["input_sha256"])
        sentence = dict(zip(by_segment, ratings(sentence_model, [row["segment_text"] for row in segments]), strict=True))
        findings = aspects_for_parts(detector, aspect_names, threshold, polarity, clauses(segments, topics))
        test_keys = {row["segment_id"] for row in test}
        gold = {(key, item.aspect, item.sentiment) for key in test_keys for item in labels[key].aspects}
        predicted = {(key, item.aspect, item.sentiment) for key in test_keys for item in findings.get(key, ())}
        metrics = {
            "segment_sentiment": score_test(np.array(sentence_labels["test"]),
                                             np.array([sentence[row["segment_id"]][0] for row in test])),
            "aspect_sentiment_on_gold_quotes": evaluate_polarity(polarity, test_aspects, test_polarity),
            "aspect_detection": set_metrics({pair[:2] for pair in gold}, {pair[:2] for pair in predicted}),
            "aspect_with_sentiment": set_metrics(gold, predicted),
        }

    by_review = defaultdict(set)
    for key, items in findings.items():
        by_review[review_key(by_segment[key])].update(item.sentiment for item in items)
    mixed = sum({"positive", "negative"} <= values for values in by_review.values())
    now = datetime.now(UTC)
    summary = {
        "stage": "P1-12", "created_at": now.isoformat(), "run_id": run_id, "seed": config.seed,
        "labels": DOCUMENT_LABELS, "aspect_classes": aspect_names, "aspect_threshold": threshold,
        "source": {
            "reviews_sha256": source["input_sha256"], "segments_sha256": source["segments_sha256"],
            "sample_segments_sha256": sha256(sample_body).hexdigest(), "annotations": str(workbook),
            "annotations_sha256": sha256(book).hexdigest(), "cluster": cluster_metadata,
            "p1_11_run": document_run, "p1_11_splits_sha256": sha256(split_body).hexdigest(),
            "p1_11_selected_model": prior["selected_model"],
            "p1_11_model_sha256": prior["models"][prior["selected_model"]]["artifact_sha256"],
        },
        "settings": {"C_candidates": config.sentiment.c_candidates,
                     "aspect_thresholds": config.sentiment.aspect_threshold_candidates},
        "confirmed_segments": len(labels), "confirmed_aspect_ratings": sum(len(row.aspects) for row in labels.values()),
        "training_exclusions": dict(Counter(row["reason"] for row in exclusions)),
        "splits": {name: {"segments": len(rows), "reviews": len({review_key(row) for row in rows}),
                          "segment_labels": dict(Counter(sentence_labels[name])), "aspect_ratings": sum(
                              len(labels[row["segment_id"]].aspects) for row in rows
                          )} for name, rows in partitions.items()},
        "corpus": {"reviews": len(reviews), "document_ratings": len(review_predictions), "segments": len(segments),
                   "segments_with_aspects": len(findings), "aspect_ratings": sum(map(len, findings.values())),
                   "reviews_with_positive_and_negative_aspects": mixed},
        "metrics": metrics, "tuning": {"segment_sentiment": sentence_tuning, "aspect_detection": detector_tuning,
                                      "aspect_sentiment": aspect_tuning},
        "versions": {"python": platform.python_version(), **{name: version(name) for name in (
            "steam-absa", "numpy", "scikit-learn", "joblib", "openpyxl", "matplotlib", "scipy",
        )}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "artifacts.py", "evidence.py", "preprocess.py", "aspect_annotations.py", "fragment_models.py",
            "fragment_sentiment.py", "fragment_report.py",
        )},
    }
    parent = config.results_dir / "predictions" / run_id
    directory = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(directory) as pending:
        write_jsonl(pending / "segments.jsonl", prediction_rows(
            reviews, segments, topics, review_predictions, sentence, findings, review_splits,
        ))
        write_jsonl(pending / "reviews.jsonl", review_rows(reviews, review_predictions, by_review))
        write_jsonl(pending / "exclusions.jsonl", exclusions)
        write_jsonl(pending / "evaluation_segments.jsonl", (
            {"segment_id": row["segment_id"], "split": name} for name, rows in partitions.items() for row in rows
        ))
        artifacts = {"segment_sentiment": sentence_model, "aspect_detection": detector, "aspect_sentiment": polarity}
        for name, model in artifacts.items():
            dump(model, pending / f"{name}.joblib", compress=3)
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        save_fragment_report(pending, summary)
        (pending / "summary.json").write_bytes(json_bytes(summary))
    LOGGER.info("P1-12 %s: %d sentences, %d ratings, %d mixed reviews; results in %s",
                run_id, len(segments), summary["corpus"]["aspect_ratings"], mixed, directory)
    return directory, summary
