"""Join existing results and check where aspect analysis exposes a negative thread."""

import csv
import json
import logging
import platform
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .experiment_c_report import save_report
from .h2 import EXCERPT_CUES, QUALIFIED_PRAISE, checked_quote, excerpt_order
from .playtime import load_informativeness, load_predictions
from .reason_rules import aspect_cues


LOGGER = logging.getLogger(__name__)
NEGATIVE_VOTE_DISAGREEMENT = "nonnegative_text_negative_vote"


def published_stage(config: ExperimentConfig, stage: str, run_id: str, stamp: str) -> tuple[Path, dict]:
    path = config.part2_results_dir / stage.lower() / run_id / validate_id(stamp)
    meta = json.loads((path / "summary.json").read_bytes())
    if meta["stage"] != stage or meta["run_id"] != run_id or meta.get("status", "complete") != "complete":
        raise ValueError(f"{stamp} is not a completed {stage} run for {run_id}")
    return path, meta


def indexed_reviews(rows: list[dict], expected: set, name: str) -> dict:
    by_key = {review_key(row): row for row in rows}
    if len(rows) != len(by_key) or by_key.keys() != expected:
        raise ValueError(f"{name} must cover the selected reviews exactly once")
    return by_key


def checked_table(path: Path, digest: str) -> tuple[bytes, list[dict]]:
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"{path} differs from its manifest")
    return content, list(csv.DictReader(StringIO(content.decode("utf-8-sig"), newline="")))


def read_segments(config: ExperimentConfig, run_id: str, p1_15: dict, h2: dict, h4: dict,
                  originals: dict, scope: int | None) -> tuple[dict, str]:
    upstream = p1_15["source"]
    prediction_run = validate_id(upstream["p1_12_run"])
    path = config.results_dir / "predictions" / run_id / prediction_run
    meta = json.loads((path / "summary.json").read_bytes())
    hashes = meta["artifacts_sha256"]
    source = meta["source"]
    if (meta["stage"] != "P1-12" or meta["run_id"] != run_id
            or source["reviews_sha256"] != upstream["reviews_sha256"] or source["segments_sha256"] != upstream["segments_sha256"]
            or hashes["reviews.jsonl"] != upstream["review_predictions_sha256"]
            or h2["source"]["p1_11_run"] != source["p1_11_run"]
            or h4["source"]["p1_11_run"] != source["p1_11_run"]
            or h4["source"]["p1_12_run"] != prediction_run
            or h4["source"]["p1_12_segment_predictions_sha256"] != hashes["segments.jsonl"]
            or h4["source"]["processed_reviews_sha256"] != source["reviews_sha256"]):
        raise ValueError("P1-12, P2-04 and P2-06 must use the same model lineage and review corpus")
    by_review = defaultdict(dict)
    seen = set()
    segments = read_checked(path / "segments.jsonl", hashes["segments.jsonl"])
    if len(segments) != meta["corpus"]["segments"]:
        raise ValueError("P1-12 segment count differs from the manifest")
    for row in segments:
        if scope is not None and row["app_id"] != scope:
            continue
        key = review_key(row)
        ident = row["segment_id"]
        if key not in originals or ident in seen:
            raise ValueError(f"duplicate or unknown segment {ident}")
        seen.add(ident)
        checked_quote(row, originals[key]["review_text"])
        by_review[key][ident] = {field: row[field] for field in (
            "segment_id", "segment_number", "segment_sentiment", "segment_confidence",
            "evidence", "evidence_start_char", "evidence_end_char",
        )}
    return by_review, hashes["segments.jsonl"]


def build_review(row: dict, original: dict, segments: dict, info: dict, selected: bool,
                 playtime: dict, h2: dict | None) -> dict:
    text = original["review_text"]
    key = review_key(row)
    if (playtime["recommended"] is not row["recommended"] or playtime["document_sentiment"] != row["document_sentiment"]
            or playtime["playtime_at_review"] != original.get("playtime_at_review")
            or playtime["playtime_forever"] != original.get("playtime_forever")
            or playtime["informativeness"] not in (None, info["informativeness"])):
        raise ValueError(f"P2-05 assignment differs from the source review {key}")
    if h2 is not None and any(h2[field] != row[field] for field in (
        "recommended", "document_sentiment", "aspects", "recommendation_reasons",
    )):
        raise ValueError(f"P2-04 assessment differs from the P1-15 review {key}")
    negative = sorted({item["aspect"] for item in row["aspects"] if item["aspect_sentiment"] == "negative"})
    if h2 is not None and negative != h2["negative_aspects"]:
        raise ValueError(f"P2-04 negative aspects differ from P1-15 for {key}")
    for aspect in row["aspects"]:
        ident = aspect["segment_id"]
        segment = segments[ident]
        checked_quote(aspect, text)
        if (segment["segment_sentiment"] != aspect["segment_sentiment"]
                or not segment["evidence_start_char"] <= aspect["evidence_start_char"]
                < aspect["evidence_end_char"] <= segment["evidence_end_char"]):
            raise ValueError(f"aspect does not match P1-12 fragment {ident}")
        for target in aspect["targets"]:
            checked_quote({**target, "segment_id": ident}, text, field="target")
            if not aspect["evidence_start_char"] <= target["target_start_char"] < target["target_end_char"] <= aspect["evidence_end_char"]:
                raise ValueError(f"target is outside its aspect quote for {ident}")
    for reason in [*row["recommendation_reasons"], *(reason for item in row["aspects"] for reason in item["reasons"])]:
        checked_quote(reason, text)
        checked_quote(reason, text, field="reason")
        quote_start, quote_end = reason["evidence_start_char"], reason["evidence_end_char"]
        fragment = segments.get(reason["segment_id"])
        if (fragment is None or not fragment["evidence_start_char"] <= quote_start < quote_end <= fragment["evidence_end_char"]
                or not quote_start <= reason["reason_start_char"] < reason["reason_end_char"] <= quote_end):
            raise ValueError(f"reason and quote cannot be traced to the original text for {key}")
    divergence = h2["divergence"] if h2 else None
    situation = h2["situation"] if h2 else None
    return {
        **row, "review_text": text, "language": original["language"], "timestamp_created": original["timestamp_created"],
        "timestamp_updated": original["timestamp_updated"], "playtime_forever": playtime["playtime_forever"],
        "playtime_group": playtime["group"], "playtime_issue": playtime["time_issue"],
        "informativeness": info["informativeness"], "informativeness_confidence": info["confidence"],
        "informativeness_source": info["prediction_source"], "included_by_informativeness": selected,
        "situation": situation, "recommendation_disagreement": divergence,
        "negative_aspects": negative, "hidden_negative_thread": divergence == NEGATIVE_VOTE_DISAGREEMENT and bool(negative),
        "segments": sorted(segments.values(), key=lambda item: item["segment_number"]),
    }


def summarize_cohort(rows: list[dict]) -> dict:
    hidden = [row for row in rows if row["hidden_negative_thread"]]
    return {
        "reviews": len(rows),
        "negative_votes": sum(row["recommended"] is False for row in rows),
        "negative_vote_nonnegative_text": sum(row["recommendation_disagreement"] == NEGATIVE_VOTE_DISAGREEMENT
                                              for row in rows),
        "hidden_negative_threads": len(hidden), "s2_hidden_negative_threads": sum(row["situation"] == "S2" for row in hidden),
        "with_negative_target": sum(any(item["aspect_sentiment"] == "negative" and item["targets"] for item in row["aspects"])
                                    for row in hidden),
        "with_negative_reason": sum(any(item["aspect_sentiment"] == "negative" and item["reasons"] for item in row["aspects"])
                                    for row in hidden),
    }


def evidence_examples(rows: list[dict]) -> list[dict]:
    candidates = [(row, rating) for row in rows if row["hidden_negative_thread"] and row["situation"] == "S2"
                  for rating in row["aspects"] if rating["aspect_sentiment"] == "negative"]
    frequency = Counter(aspect for row in rows for aspect in row["negative_aspects"])
    results = []
    seen = set()
    for role in ("mixed", "object", "reason"):
        eligible = []
        for row, rating in candidates:
            if review_key(row) in seen or len(rating["evidence"]) > 230:
                continue
            positive = [item for item in row["aspects"] if item["aspect_sentiment"] == "positive"
                        and item["aspect"] != rating["aspect"] and EXCERPT_CUES["positive"].search(item["evidence"])
                        and not QUALIFIED_PRAISE.search(item["evidence"]) and len(item["evidence"]) <= 190]
            if ((role == "mixed" and positive and rating["aspect"] in aspect_cues(rating["evidence"])
                 and EXCERPT_CUES["negative"].search(rating["evidence"]))
                    or (role == "object" and rating["targets"]) or (role == "reason" and rating["reasons"])):
                eligible.append((row, rating, min(positive, key=excerpt_order, default=None)))
        if not eligible:
            continue
        if role == "mixed":
            eligible.sort(key=lambda case: (-frequency[case[1]["aspect"]],
                                            len(case[1]["evidence"]) + len(case[2]["evidence"]), review_key(case[0])))
        else:
            eligible.sort(key=lambda case: (excerpt_order(case[1]), review_key(case[0])))
        row, rating, praise = eligible[0]
        seen.add(review_key(row))
        results.append({"role": role, "app_id": row["app_id"], "review_id": row["review_id"],
                        "recommended": row["recommended"], "document_sentiment": row["document_sentiment"],
                        "negative_rating": rating, "positive_rating": praise if role == "mixed" else None})
    return results


def holdout_check(rows: list[dict], disputes: list[dict], expected: int) -> tuple[dict, list[dict]]:
    by_key = {review_key(row): row for row in rows}
    cases = []
    for review in disputes:
        if review["human_disagreement"] != NEGATIVE_VOTE_DISAGREEMENT:
            continue
        joined = by_key[review_key(review)]
        if review["review_text"] != joined["review_text"] or review["recommended"] is not joined["recommended"]:
            raise ValueError("P2-06 held-out review differs from the source of experiment C")
        checked_negatives = [item for item in review["fragments"] if item["gold_sentiment"] == "negative"]
        for item in checked_negatives:
            checked_quote(item, joined["review_text"])
        cases.append({
            "app_id": review["app_id"], "review_id": review["review_id"],
            "gold_document_sentiment": review["gold_document_sentiment"], "predicted_document_sentiment": joined["document_sentiment"],
            "negative_aspects": joined["negative_aspects"], "checked_negative_fragments": checked_negatives,
        })
    if len(cases) != expected or len({review_key(row) for row in cases}) != expected:
        raise ValueError("P2-06 counts do not match the confirmed held-out disagreements")
    return {"confirmed_disagreements": len(cases),
            "with_predicted_negative_aspect": sum(bool(row["negative_aspects"]) for row in cases)}, cases


def run_experiment_c(config: ExperimentConfig, *, run_id: str, h2_run: str, playtime_run: str, h4_run: str,
                     informativeness_run: str | None = None, app_id: int | None = None) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    h2_path, h2 = published_stage(config, "P2-04", run_id, h2_run)
    time_path, time = published_stage(config, "P2-05", run_id, playtime_run)
    h4_path, h4 = published_stage(config, "P2-06", run_id, h4_run)
    scope = h2["app_id"] if app_id is None else app_id
    if any(meta["app_id"] != scope for meta in (h2, time, h4)):
        raise ValueError("P2-04, P2-05 and P2-06 must describe the same App ID scope")
    reason_run = validate_id(h2["source"]["p1_15_run"])
    rows, originals, reason_meta, _ = load_predictions(config, run_id, reason_run, scope)
    h2_source, time_source = h2["source"], time["source"]
    original_hash = reason_meta["source"]["reviews_sha256"]
    if (h2_source["processed_reviews_sha256"] != original_hash
            or reason_meta["reviews_output_sha256"] != h2_source["p1_15_reviews_sha256"]
            or reason_meta["reviews_output_sha256"] != time_source["p1_15_reviews_sha256"]
            or h2_source["p1_12_run"] != reason_meta["source"]["p1_12_run"]
            or time_source["p1_lineage"]["reviews_sha256"] != original_hash or time["time_field"] != "playtime_at_review"):
        raise ValueError("P2-04 and P2-05 must refer to the same P1-15 and P1-05 results")

    time_info = time_source["p2_02"]
    info_run = informativeness_run or (time_info["run"] if time_info else None)
    if info_run is None:
        raise ValueError("pass --informativeness-run if P2-05 did not record a P2-02 run")
    info, info_source = load_informativeness(config, run_id, info_run, originals, original_hash, scope)
    if time_info and time_info["predictions_sha256"] != info_source["predictions_sha256"]:
        raise ValueError("P2-02 and the informativeness fields used in P2-05 differ")
    if not info_source["selection_sha256"] or not info_source["included_classes"]:
        raise ValueError("P2-02 results must include a selection mask and its configured classes")
    mask_path = config.part2_results_dir / "p2-02" / run_id / info_run / "selection.jsonl"
    mask = indexed_reviews([row for row in read_checked(mask_path, info_source["selection_sha256"])
                            if scope in (None, row["app_id"])], set(originals), "P2-02 selection")
    if any(mask[key]["included"] is not (row["informativeness"] in info_source["included_classes"])
           for key, row in info.items()):
        raise ValueError("P2-02 selection disagrees with the stored informativeness policy")
    known = {review_key(row) for row in rows if row["recommended"] is not None}
    h2_hashes, time_hashes = h2["artifacts_sha256"], time["artifacts_sha256"]
    situations = indexed_reviews(read_checked(h2_path / "review_situations.jsonl", h2_hashes["review_situations.jsonl"]),
                                 known, "P2-04 situations")
    times = indexed_reviews(read_checked(time_path / "review_groups.jsonl", time_hashes["review_groups.jsonl"]),
                             set(originals), "P2-05 time groups")
    segments, segment_hash = read_segments(config, run_id, reason_meta, h2, h4, originals, scope)
    if scope == reason_meta["app_id"] and sum(map(len, segments.values())) != reason_meta["counts"]["segments"]:
        raise ValueError("P1-12 fragment coverage differs from P1-15")
    combined = []
    for row in rows:
        key = review_key(row)
        combined.append(build_review(row, originals[key], segments.get(key, {}), info[key], mask[key]["included"],
                                     times[key], situations.get(key)))

    cohorts = {"full": summarize_cohort(combined), "filtered": summarize_cohort(
        [row for row in combined if row["included_by_informativeness"]]
    )}
    total = cohorts["full"]
    if (total["negative_votes"] != h2["negative_recommendations"]
            or total["negative_vote_nonnegative_text"] != h2["divergences"].get(NEGATIVE_VOTE_DISAGREEMENT, 0)
            or total["s2_hidden_negative_threads"] != h2["main_case"]):
        raise ValueError("the joined cohort disagrees with the P2-04 counts")
    situations_csv, situation_table = checked_table(h2_path / "situations.csv", h2_hashes["situations.csv"])
    association_csv, association_table = checked_table(h2_path / "associations.csv", h2_hashes["associations.csv"])
    observed = Counter(row["situation"] for row in combined if row["recommended"] is not None)
    if any(observed[row["situation"]] != int(row["exclusive_reviews"]) for row in situation_table):
        raise ValueError("the joined cohort disagrees with the P2-04 situations table")
    hidden = [row for row in combined if row["hidden_negative_thread"]]
    aspects = Counter(aspect for row in hidden for aspect in row["negative_aspects"])
    if any(aspects[row["aspect"]] != int(row["nonnegative_text_negative_vote_with_aspect_negative"])
           for row in association_table) or not aspects.keys() <= {row["aspect"] for row in association_table}:
        raise ValueError("the joined negative aspects disagree with the P2-04 associations table")
    time_groups = defaultdict(list)
    for row in combined:
        time_groups[row["playtime_group"]].append(row)
    by_time = [{"group": item["group"], **summarize_cohort(time_groups[item["group"]])} for item in time["groups"]]
    if any(row["reviews"] != item["reviews"] for row, item in zip(by_time, time["groups"], strict=True)):
        raise ValueError("the joined time groups disagree with the P2-05 counts")
    h4_hashes = h4["artifacts_sha256"]
    holdout, checked = holdout_check(combined, read_checked(h4_path / "disagreements.jsonl", h4_hashes["disagreements.jsonl"]),
                                     h4["disagreements"]["human"].get(NEGATIVE_VOTE_DISAGREEMENT, 0))
    examples = evidence_examples(hidden)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-07" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-07", "status": "complete", "experiment": "C", "run_id": run_id, "app_id": scope,
        "seed": config.seed, "created_at": now.isoformat(), "cohorts": cohorts, "by_playtime": by_time,
        "by_negative_aspect": dict(aspects), "holdout_check": holdout,
        "source": {"p1_15_run": reason_run, "p1_15_reviews_sha256": reason_meta["reviews_output_sha256"],
                   "p1_lineage": reason_meta["source"], "p1_12_segment_predictions_sha256": segment_hash,
                   "p1_11_model": h4["source"]["p1_11_model"],
                   "p1_11_model_sha256": h4["source"]["p1_11_model_sha256"],
                   "p1_12_models_sha256": h4["source"]["p1_12_models_sha256"],
                   "p2_02": info_source, "p2_04_run": h2_run, "p2_04_summary_sha256": file_hash(h2_path / "summary.json"),
                   "p2_04_situations_sha256": h2_hashes["situations.csv"],
                   "p2_04_associations_sha256": h2_hashes["associations.csv"],
                   "p2_05_run": playtime_run, "p2_05_groups_sha256": time_hashes["review_groups.jsonl"],
                   "p2_06_run": h4_run, "p2_06_disagreements_sha256": h4_hashes["disagreements.jsonl"]},
        "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa"),
                     "matplotlib": version("matplotlib"), "p1_15": reason_meta["versions"]},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
            "experiment_c.py", "experiment_c_report.py", "playtime.py", "h2.py",
        )},
    }
    with publish_directory(directory) as pending:
        write_jsonl(pending / "reviews.jsonl", combined)
        write_jsonl(pending / "negative_threads.jsonl", hidden)
        write_jsonl(pending / "heldout_disagreements.jsonl", checked)
        write_jsonl(pending / "examples.jsonl", examples)
        write_bytes(pending / "p2-04-situations.csv", situations_csv)
        write_bytes(pending / "p2-04-associations.csv", association_csv)
        save_report(pending, summary, association_table, examples, checked, h4["b_aspects"]["detection_with_sentiment"]["f1"])
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-07 %s: %d reviews, %d hidden negative threads (%d in S2), %s",
                run_id, total["reviews"], total["hidden_negative_threads"], total["s2_hidden_negative_threads"], directory)
    return directory, summary
