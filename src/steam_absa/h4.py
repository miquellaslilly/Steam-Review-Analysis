"""Compare saved document and fragment predictions on a common held-out sample."""

import json
import logging
import platform
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, read_jsonl, write_bytes, write_jsonl
from .aspect_annotations import fragment_labels
from .collect import validate_id
from .config import ExperimentConfig
from .document_annotations import DOCUMENT_LABELS, workbook_labels
from .fragment_models import set_metrics
from .h4_report import save_report
from .sentiment import score_test


LOGGER = logging.getLogger(__name__)
EXPERIMENTS = {"A": "experiment-a", "B": "experiment-b"}


def checked_workbook(path: Path, expected: str) -> bytes:
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"{path} differs from the original annotation workbook")
    return content


def load_holdout(config: ExperimentConfig, run_id: str, prediction_run: str, workbook: Path | None,
                 app_id: int | None) -> tuple[list[dict], list[dict], dict, dict]:
    fragment_dir = config.results_dir / "predictions" / run_id / prediction_run
    fragments = json.loads((fragment_dir / "summary.json").read_bytes())
    lineage = fragments["source"]
    documents_run = validate_id(lineage["p1_11_run"])
    document_dir = config.results_dir / "sentiment" / run_id / documents_run
    documents = json.loads((document_dir / "summary.json").read_bytes())
    model = documents["selected_model"]
    model_hash = documents["models"][model]["artifact_sha256"]
    if (fragments["stage"] != "P1-12" or documents["stage"] != "P1-11"
            or fragments["run_id"] != run_id or documents["run_id"] != run_id
            or lineage["reviews_sha256"] != documents["source"]["processed_reviews_sha256"]
            or lineage["p1_11_selected_model"] != model or lineage["p1_11_model_sha256"] != model_hash):
        raise ValueError("the P1-12 run must use the selected P1-11 model and the same processed corpus")

    split_rows = read_checked(document_dir / "splits.jsonl", lineage["p1_11_splits_sha256"])
    splits = {review_key(row): row for row in split_rows}
    if len(splits) != len(split_rows):
        raise ValueError("duplicate P1-11 review IDs in the split manifest")
    doc_test = {key for key, row in splits.items() if row["split"] == "test"}
    test_path = document_dir / "test_predictions.jsonl"
    test_bytes = test_path.read_bytes()
    document_rows = read_jsonl(test_path, content=test_bytes)
    test_documents = {review_key(row): row for row in document_rows}
    if (len(document_rows) != len(test_documents) or test_documents.keys() != doc_test
            or len(doc_test) != documents["splits"]["test"]["reviews"]):
        raise ValueError("P1-11 test predictions differ from the documented review split")

    samples = config.data_dir / "annotations" / run_id
    sample_reviews = {row["review_id"]: row for row in read_checked(
        samples / "sample_reviews.jsonl", documents["source"]["sample_reviews_sha256"]
    )}
    sample_segments = {row["segment_id"]: row for row in read_checked(
        samples / "sample_segments.jsonl", lineage["sample_segments_sha256"]
    )}
    fragment_book = checked_workbook(workbook or Path(lineage["annotations"]), lineage["annotations_sha256"])
    document_hash = documents["source"]["annotation_sha256"]
    document_book = (fragment_book if document_hash == lineage["annotations_sha256"] else
                     checked_workbook(Path(documents["source"]["annotation_workbook"]), document_hash))
    gold_document = workbook_labels(document_book, sample_reviews)
    gold_segment = fragment_labels(fragment_book, sample_segments)
    for key, row in test_documents.items():
        if (gold_document.get(key[1]) != ("yes", row["document_sentiment"])
                or splits[key]["document_sentiment"] != row["document_sentiment"]):
            raise ValueError(f"P1-11 label must match the confirmed review for {key}")

    hashes = fragments["artifacts_sha256"]
    split_segments = read_checked(fragment_dir / "evaluation_segments.jsonl", hashes["evaluation_segments.jsonl"])
    segment_ids = set()
    for row in split_segments:
        key = row["segment_id"]
        if key in segment_ids or key not in gold_segment or splits[review_key(sample_segments[key])]["split"] != row["split"]:
            raise ValueError(f"inconsistent or unchecked P1-12 split for {key}")
        segment_ids.add(key)
    fragment_test = {row["segment_id"] for row in split_segments if row["split"] == "test"}
    test_reviews = {review_key(sample_segments[key]) for key in fragment_test}
    if (len(fragment_test) != fragments["splits"]["test"]["segments"]
            or len(test_reviews) != fragments["splits"]["test"]["reviews"]):
        raise ValueError("P1-12 test fragments differ from the documented split")
    common = {key for key in test_reviews & doc_test if app_id in (None, key[0])}
    if not common:
        raise ValueError("the two runs have no shared checked test reviews in this scope")
    common_segments = {key for key in fragment_test if review_key(sample_segments[key]) in common}

    processed = config.data_dir / "processed" / run_id / "reviews.jsonl"
    original_rows = [row for row in read_checked(processed, lineage["reviews_sha256"]) if review_key(row) in common]
    original = {review_key(row): row for row in original_rows}
    cached_rows = [row for row in read_checked(fragment_dir / "reviews.jsonl", hashes["reviews.jsonl"])
                   if review_key(row) in common]
    cached = {review_key(row): row for row in cached_rows}
    if original.keys() != common or cached.keys() != common or len(original_rows) != len(common) or len(cached_rows) != len(common):
        raise ValueError("missing or duplicate P1-12 review predictions or source reviews")

    reviews = []
    for key in sorted(common):
        vote = original[key]["recommended"]
        predicted = test_documents[key]["predictions"][model]
        if (predicted not in DOCUMENT_LABELS or predicted != cached[key]["document_sentiment"]
                or vote is not cached[key]["recommended"]):
            raise ValueError(f"P1-12 cache differs from the original P1-11 prediction or vote for {key}")
        reviews.append({"app_id": key[0], "review_id": key[1], "review_text": original[key]["review_text"],
                        "recommended": vote, "gold_document_sentiment": test_documents[key]["document_sentiment"],
                        "predicted_document_sentiment": predicted, "confidence": cached[key]["document_confidence"]})

    segments = {}
    for row in read_checked(fragment_dir / "segments.jsonl", hashes["segments.jsonl"]):
        segment_id = row["segment_id"]
        if segment_id not in common_segments:
            continue
        key = review_key(row)
        document = cached.get(key)
        if (segment_id in segments or key != review_key(sample_segments[segment_id])
                or row["split"] != "test" or row["segment_text"] != sample_segments[segment_id]["segment_text"]
                or row["segment_sentiment"] not in DOCUMENT_LABELS or document is None
                or row["document_sentiment"] != document["document_sentiment"]
                or row["recommended"] is not document["recommended"]):
            raise ValueError(f"inconsistent P1-12 prediction for {segment_id}")
        left, right = row["evidence_start_char"], row["evidence_end_char"]
        original_text = original[key]["review_text"]
        if not 0 <= left < right <= len(original_text) or original_text[left:right] != row["evidence"]:
            raise ValueError(f"P1-12 evidence differs from the original text for {segment_id}")
        for aspect in row["aspects"]:
            start, end = aspect["evidence_start_char"], aspect["evidence_end_char"]
            if not left <= start < end <= right or original_text[start:end] != aspect["evidence"]:
                raise ValueError(f"P1-12 aspect quote differs from the original fragment for {segment_id}")
        segments[segment_id] = {
            "app_id": key[0], "review_id": key[1], "segment_id": segment_id, "segment_number": row["segment_number"],
            "evidence": row["evidence"], "evidence_start_char": left, "evidence_end_char": right,
            "gold_sentiment": gold_segment[segment_id].sentiment, "a": row["document_sentiment"],
            "b": row["segment_sentiment"], "b_confidence": row["segment_confidence"],
            "gold_aspects": [{"aspect": item.aspect, "aspect_sentiment": item.sentiment, "evidence_clean": item.evidence}
                             for item in gold_segment[segment_id].aspects],
            "predicted_aspects": row["aspects"],
        }
    if segments.keys() != common_segments:
        raise ValueError("missing P1-12 predictions for some checked test fragments")
    paired = sorted(segments.values(), key=lambda row: (*review_key(row), row["segment_number"]))
    source = {
        "p1_11_run": documents_run, "p1_12_run": prediction_run,
        "p1_11_model": model, "p1_11_model_sha256": model_hash,
        "p1_12_models_sha256": {name: digest for name, digest in hashes.items() if name.endswith(".joblib")},
        "p1_11_test_predictions_sha256": sha256(test_bytes).hexdigest(),
        "p1_11_splits_sha256": lineage["p1_11_splits_sha256"],
        "p1_12_evaluation_segments_sha256": hashes["evaluation_segments.jsonl"],
        "p1_12_review_predictions_sha256": hashes["reviews.jsonl"],
        "p1_12_segment_predictions_sha256": hashes["segments.jsonl"],
        "processed_reviews_sha256": lineage["reviews_sha256"],
        "document_annotations_sha256": document_hash, "segment_annotations_sha256": lineage["annotations_sha256"],
        "p1_12_clusters": lineage["cluster"], "p1_12_aspect_threshold": fragments["aspect_threshold"],
        "p1_11_seed": documents["seed"], "p1_12_seed": fragments["seed"],
    }
    sizes = {"p1_11_test_reviews": sum(app_id in (None, key[0]) for key in doc_test),
             "p1_12_test_reviews": sum(app_id in (None, key[0]) for key in test_reviews),
             "common_reviews": len(common), "common_fragments": len(paired)}
    return reviews, paired, source, sizes


def local_metrics(rows: list[dict], arm: str) -> dict:
    by_review = defaultdict(list)
    for row in rows:
        by_review[review_key(row)].append(row[arm] == row["gold_sentiment"])
    result = score_test(np.array([row["gold_sentiment"] for row in rows]), np.array([row[arm] for row in rows]))
    return {**result, "equal_review_accuracy": mean(map(mean, by_review.values()))}


def outcome_counts(rows: list[dict]) -> dict[str, int]:
    cases = {(True, True): "both_correct", (True, False): "only_a_correct",
             (False, True): "only_b_correct", (False, False): "both_incorrect"}
    counts = dict.fromkeys(cases.values(), 0)
    for row in rows:
        gold = row["gold_sentiment"]
        counts[cases[row["a"] == gold, row["b"] == gold]] += 1
    return counts


def disagreement(vote: bool | None, sentiment: str) -> str | None:
    if vote is False and sentiment in ("positive", "neutral"):
        return "nonnegative_text_negative_vote"
    if vote is True and sentiment == "negative":
        return "negative_text_positive_vote"
    return None


def analyze_disagreements(reviews: list[dict], paired: list[dict]) -> tuple[list[dict], dict]:
    by_review = defaultdict(list)
    for row in paired:
        by_review[review_key(row)].append({field: row[field] for field in (
            "segment_id", "evidence", "evidence_start_char", "evidence_end_char", "gold_sentiment", "b", "predicted_aspects",
        )})
    details = []
    tally = {"model": Counter(), "human": Counter()}
    for row in reviews:
        vote = row["recommended"]
        model = disagreement(vote, row["predicted_document_sentiment"])
        human = disagreement(vote, row["gold_document_sentiment"])
        for name, value in (("model", model), ("human", human)):
            if value:
                tally[name][value] += 1
        if model or human:
            details.append({**row, "model_disagreement": model, "human_disagreement": human,
                            "fragments": by_review[review_key(row)]})
    return details, {"model": dict(tally["model"]), "human": dict(tally["human"]),
                     "negative_votes": sum(row["recommended"] is False for row in reviews),
                     "positive_votes": sum(row["recommended"] is True for row in reviews),
                     "unknown_votes": sum(row["recommended"] is None for row in reviews)}


def compare_sentiment(config: ExperimentConfig, *, run_id: str, prediction_run: str,
                      workbook: Path | None = None, app_id: int | None = None) -> tuple[Path, dict]:
    run_id, prediction_run = map(validate_id, (run_id, prediction_run))
    reviews, paired, source, sizes = load_holdout(config, run_id, prediction_run, workbook, app_id)
    comparison = {"A": local_metrics(paired, "a"), "B": local_metrics(paired, "b")}
    document = score_test(np.array([row["gold_document_sentiment"] for row in reviews]),
                          np.array([row["predicted_document_sentiment"] for row in reviews]))
    gold = {(row["segment_id"], item["aspect"], item["aspect_sentiment"]) for row in paired for item in row["gold_aspects"]}
    predicted = {(row["segment_id"], item["aspect"], item["aspect_sentiment"])
                 for row in paired for item in row["predicted_aspects"]}
    aspects = {"detection": set_metrics({row[:2] for row in gold}, {row[:2] for row in predicted}),
               "detection_with_sentiment": set_metrics(gold, predicted)}
    disagreements, votes = analyze_disagreements(reviews, paired)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-06" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-06", "status": "complete", "run_id": run_id, "app_id": app_id, "created_at": now.isoformat(),
        "seed": config.seed, "source": source, "sample": sizes, "labels": DOCUMENT_LABELS,
        "evaluation": "paired_checked_segment_sentiment_on_common_test_review_ids",
        "models_retrained": False, "local_comparison": comparison, "a_document_metrics": document,
        "b_aspects": aspects, "paired_outcomes": outcome_counts(paired), "disagreements": votes,
        "versions": {"python": platform.python_version(), **{package: version(package)
                     for package in ("steam-absa", "scikit-learn", "numpy", "matplotlib", "openpyxl")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "h4.py", "h4_report.py", "sentiment.py", "fragment_models.py", "aspect_annotations.py", "document_annotations.py",
        )},
    }
    with publish_directory(directory) as pending:
        for arm, folder in EXPERIMENTS.items():
            path = pending / folder
            path.mkdir()
            write_jsonl(path / "fragments.jsonl", (
                {**{field: row[field] for field in ("app_id", "review_id", "segment_id", "segment_number",
                                                   "evidence", "evidence_start_char", "evidence_end_char", "gold_sentiment")},
                 "predicted_sentiment": row[arm.lower()],
                 **({"confidence": row["b_confidence"], "gold_aspects": row["gold_aspects"],
                     "predicted_aspects": row["predicted_aspects"]} if arm == "B" else {})}
                for row in paired
            ))
            metrics = {"experiment": arm, "sample": sizes, "metrics_at_fragment_level": comparison[arm],
                       "created_at": summary["created_at"], "seed": config.seed, "source": source}
            if arm == "A":
                write_jsonl(path / "reviews.jsonl", reviews)
                metrics["metrics_at_review_level"] = document
            else:
                metrics["aspect_metrics"] = aspects
            write_bytes(path / "summary.json", json_bytes(metrics))
        write_jsonl(pending / "disagreements.jsonl", disagreements)
        save_report(pending, summary, disagreements)
        summary["artifacts_sha256"] = {str(path.relative_to(pending)): file_hash(path)
                                       for path in sorted(pending.rglob("*")) if path.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-06 %s: %d reviews, %d test fragments, macro-F1 A=%.3f B=%.3f, %s",
                run_id, len(reviews), len(paired), comparison["A"]["macro_f1"], comparison["B"]["macro_f1"], directory)
    return directory, summary
