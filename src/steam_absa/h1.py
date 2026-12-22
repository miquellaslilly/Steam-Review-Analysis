"""Compare a fixed aspect pipeline before and after the P2-02 review filter."""

import json
import logging
import platform
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .aspect_annotations import fragment_labels
from .collect import validate_id
from .config import ExperimentConfig, INFORMATIVENESS_CLASSES
from .fragment_models import set_metrics
from .h1_report import save_comparison
from .reasons import ReasonInputs, load_reason_inputs, review_rows


LOGGER = logging.getLogger(__name__)
INCLUDED_CLASSES = {"medium", "high"}
ReviewKey = tuple[int, str]


def load_selection(directory: Path, run_id: str, inputs: ReasonInputs) -> tuple[dict, dict, dict]:
    meta = json.loads((directory / "summary.json").read_bytes())
    if (meta["stage"] != "P2-02" or meta["run_id"] != run_id or meta["app_id"] != inputs.scope
            or meta["source"]["processed_reviews_sha256"] != inputs.prediction_summary["source"]["reviews_sha256"]
            or set(meta["settings"]["included_classes"]) != INCLUDED_CLASSES):
        raise ValueError("P2-02 selection must cover the same corpus and include medium and high")
    files = meta["artifacts_sha256"]
    prediction_rows = read_checked(directory / "predictions.jsonl", files["predictions.jsonl"])
    decision_rows = read_checked(directory / "selection.jsonl", files["selection.jsonl"])
    predictions = {review_key(row): row for row in prediction_rows}
    decisions = {review_key(row): row["included"] for row in decision_rows}
    expected = {key for key in inputs.originals if inputs.scope in (None, key[0])}
    if (len(prediction_rows) != len(predictions) or len(decision_rows) != len(decisions)
            or predictions.keys() != expected or decisions.keys() != expected
            or {review_key(row) for row in inputs.reviews} != expected):
        raise ValueError("P2-02 selection needs exactly one decision per corpus review")
    if any(row["informativeness"] not in INFORMATIVENESS_CLASSES
           or decisions[key] is not (row["informativeness"] in INCLUDED_CLASSES)
           for key, row in predictions.items()):
        raise ValueError("P2-02 inclusion decision conflicts with the predicted class")

    test_rows = read_checked(directory / "test_predictions.jsonl", files["test_predictions.jsonl"])
    test_keys = {review_key(row) for row in test_rows}
    if (len(test_rows) != len(test_keys)
            or test_keys != {key for key, row in predictions.items() if row["split"] == "test"}
            or any(row["checked"] != "yes" or row["split"] != "test"
                   or row["included"] is not decisions[review_key(row)]
                   for row in test_rows)):
        raise ValueError("P2-02 test rows must match checked, held-out selection decisions")
    return predictions, decisions, meta


def common_test(config: ExperimentConfig, run_id: str, inputs: ReasonInputs,
                predictions: dict, workbook: Path | None) -> tuple[dict, dict]:
    meta = inputs.prediction_summary
    source = meta["source"]
    annotation = workbook if workbook is not None else Path(source["annotations"])
    content = annotation.read_bytes()
    if sha256(content).hexdigest() != source["annotations_sha256"]:
        raise ValueError("the P1-07 workbook must match the one used for the selected P1-12 run")
    sample_path = config.data_dir / "annotations" / run_id / "sample_segments.jsonl"
    sample = {row["segment_id"]: row for row in read_checked(sample_path, source["sample_segments_sha256"])}
    split_file = "evaluation_segments.jsonl"
    partitions = read_checked(inputs.prediction_dir / split_file, meta["artifacts_sha256"][split_file])
    labels = fragment_labels(content, sample)
    test = {}
    for row in partitions:
        key = row["segment_id"]
        segment = sample[key]
        prediction = predictions.get(review_key(segment))
        if row["split"] == "test" and prediction is not None and prediction["split"] == "test":
            if key not in labels or key in test:
                raise ValueError(f"invalid checked P1-12 test fragment: {key}")
            test[key] = {"app_id": segment["app_id"], "review_id": segment["review_id"],
                         "segment_id": key, "segment_text": segment["segment_text"],
                         "gold": [{"aspect": label.aspect, "sentiment": label.sentiment, "evidence": label.evidence}
                                  for label in labels[key].aspects]}
    if not test:
        raise ValueError("P1-12 and P2-02 have no shared checked test fragments")
    return test, {"workbook": str(annotation), "sha256": source["annotations_sha256"]}


def evaluate_aspects(test: dict[str, dict], full: list[dict], filtered: list[dict],
                     decisions: dict[ReviewKey, bool]) -> tuple[dict, list[dict]]:
    predicted = {}
    for arm, reviews in (("full", full), ("filtered", filtered)):
        names = defaultdict(set)
        for row in reviews:
            for rating in row["aspects"]:
                key = rating["segment_id"]
                if key in test:
                    names[key].add(rating["aspect"])
        predicted[arm] = names
    checked = []
    for key, row in sorted(test.items()):
        checked.append({**row, "included": decisions[review_key(row)], "predicted_full": sorted(predicted["full"][key]),
                        "predicted_filtered": sorted(predicted["filtered"][key])})

    expected = {(row["segment_id"], label["aspect"]) for row in checked for label in row["gold"]}
    kept = {row["segment_id"] for row in checked if row["included"]}
    scores = {
        "reviews": len({review_key(row) for row in checked}),
        "reviews_kept": len({review_key(test[key]) for key in kept}),
        "segments": len(checked), "segments_kept": len(kept),
        "gold_aspects_excluded": sum(key not in kept for key, _ in expected),
    }
    for arm in ("full", "filtered"):
        findings = {(row["segment_id"], aspect) for row in checked for aspect in row[f"predicted_{arm}"]}
        scores[arm] = set_metrics(expected, findings)
        if arm == "filtered":
            scores["filtered_kept_only"] = set_metrics({pair for pair in expected if pair[0] in kept}, findings)
    return scores, checked


def summarize_arm(rows: list[dict], segments: list[dict], counts: Counter, coverage: dict) -> dict:
    reviews_by_aspect = Counter(rating for row in rows for rating in {item["aspect"] for item in row["aspects"]})
    reason_methods = Counter(reason["reason_method"] for row in rows for rating in row["aspects"]
                             for reason in rating["reasons"])
    return {
        "reviews": len(rows),
        "games": len({row["app_id"] for row in rows}),
        "recommended": sum(row["recommended"] is True for row in rows),
        "informativeness": dict(Counter(row["informativeness"] for row in rows)),
        "segments": len(segments),
        "named_cluster_segments": sum(row["cluster_status"] == "accepted" and bool(row["cluster_topic"])
                                      for row in segments),
        "reviews_with_aspect": sum(bool(row["aspects"]) for row in rows),
        "reviews_with_aspect_reason": sum(any(item["reasons"] for item in row["aspects"]) for row in rows),
        "aspect_types": len(reviews_by_aspect),
        "aspect_ratings": counts["aspect_ratings"],
        "ratings_with_reason": counts["ratings_with_reason"],
        "reasons": counts["aspect_reasons"],
        "reason_methods": dict(reason_methods),
        "by_aspect": {name: {"reviews": reviews, "ratings": coverage[name]["ratings"],
                             "ratings_with_reason": coverage[name]["with_reason"]}
                      for name, reviews in sorted(reviews_by_aspect.items())},
    }


def run_arm(inputs: ReasonInputs, selection: set[ReviewKey], predictions: dict, segments: list[dict]) -> tuple[list[dict], dict]:
    counts, coverage = Counter(), defaultdict(Counter)
    reviews = [row for row in inputs.reviews if review_key(row) in selection]
    rows = [{**row, "informativeness": predictions[review_key(row)]["informativeness"]}
            for row in review_rows(reviews, inputs.originals, inputs.segments_by_review, inputs.groups, counts, coverage)]
    arm_segments = [row for row in segments if review_key(row) in selection]
    if counts["segments"] != len(arm_segments):
        raise ValueError("P1-06 and P1-12 fragment coverage differs in the chosen arm")
    return rows, summarize_arm(rows, arm_segments, counts, coverage)


def compare_informativeness(config: ExperimentConfig, *, run_id: str, target_run: str, informativeness_run: str,
                            workbook: Path | None = None, app_id: int | None = None) -> tuple[Path, dict]:
    run_id, target_run, informativeness_run = map(validate_id, (run_id, target_run, informativeness_run))
    destination = config.part2_results_dir
    selection_dir = destination / "p2-02" / run_id / informativeness_run
    inputs = load_reason_inputs(config, run_id=run_id, target_run=target_run, app_id=app_id)
    predictions, decisions, selection_meta = load_selection(selection_dir, run_id, inputs)
    test, annotation_source = common_test(config, run_id, inputs, predictions, workbook)
    prediction = inputs.prediction_summary
    model_files = prediction["artifacts_sha256"]
    segments = read_checked(inputs.prediction_dir / "segments.jsonl", model_files["segments.jsonl"])
    if len(segments) != prediction["corpus"]["segments"]:
        raise ValueError("P1-12 fragment count differs from its manifest")
    full_keys = set(decisions)
    kept_keys = {key for key, included in decisions.items() if included}
    LOGGER.info("P2-03 %s: running the same aspect analysis for %d full and %d filtered reviews",
                run_id, len(full_keys), len(kept_keys))
    full, full_stats = run_arm(inputs, full_keys, predictions, segments)
    filtered, filtered_stats = run_arm(inputs, kept_keys, predictions, segments)
    if filtered != [row for row in full if decisions[review_key(row)]]:
        raise ValueError("the frozen pipeline returned different findings for the same review")
    evaluation, cases = evaluate_aspects(test, full, filtered, decisions)
    now = datetime.now(UTC)
    directory = destination / "p2-03" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-03", "run_id": run_id, "app_id": inputs.scope, "created_at": now.isoformat(),
        "seed": config.seed, "upstream_seeds": {"p1_12": prediction["seed"], "p2_02": selection_meta["seed"]},
        "policy": {"included_classes": sorted(INCLUDED_CLASSES), "spam_filter": False,
                   "aspect_pipeline": "fixed_p1_12_and_p1_14_predictions_with_p1_15_rules"},
        "source": {
            "p1_12_run": inputs.prediction_dir.name, "p1_14_run": target_run, "p2_02_run": informativeness_run,
            "p1_12_summary_sha256": file_hash(inputs.prediction_dir / "summary.json"),
            "p1_14_targets_sha256": inputs.target_summary["targets_sha256"],
            "p2_02_summary_sha256": file_hash(selection_dir / "summary.json"),
            "p2_02_selection_sha256": selection_meta["artifacts_sha256"]["selection.jsonl"],
            "p1_07_annotations": annotation_source, "cluster_review": prediction["source"]["cluster"],
            "p1_12_models": {name: digest for name, digest in model_files.items() if name.endswith(".joblib")},
            "p1_12_aspect_threshold": prediction["aspect_threshold"],
            "p2_02_model": selection_meta["selected_model"],
        },
        "versions": {"python": platform.python_version(), **{package: version(package)
                     for package in ("steam-absa", "scikit-learn", "matplotlib", "openpyxl")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "h1.py", "h1_report.py", "reasons.py", "reason_rules.py", "evidence.py",
        )},
        "arms": {"full": full_stats, "filtered": filtered_stats}, "aspect_test": evaluation,
    }
    with publish_directory(directory) as pending:
        for name, rows in (("full", full), ("filtered", filtered)):
            arm = pending / name
            write_jsonl(arm / "reviews.jsonl", rows)
            write_bytes(arm / "summary.json", json_bytes(summary["arms"][name]))
        write_jsonl(pending / "test_fragments.jsonl", cases)
        save_comparison(pending, summary, full, decisions, cases)
        summary["artifacts_sha256"] = {str(path.relative_to(pending)): file_hash(path)
                                       for path in sorted(pending.rglob("*")) if path.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-03 %s: both arms and comparison saved in %s", run_id, directory)
    return directory, summary
