"""Repeat experiment C on adjacent periods with the same games."""

import logging
import platform
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .audit import duplicate_text_key
from .collect import validate_id
from .config import ExperimentConfig
from .experiment_c import NEGATIVE_VOTE_DISAGREEMENT, evidence_examples, published_stage, summarize_cohort
from .h2 import SITUATIONS, association_tables, classify_review, rate, representative, save_csv
from .temporal_report import save_report


LOGGER = logging.getLogger(__name__)
MONTHS = 6
PERIODS = ("earlier", "later")


def month_boundary(end: datetime, months_back: int) -> datetime:
    year, month = divmod(end.year * 12 + end.month - 1 - months_back, 12)
    return datetime(year, month + 1, 1, tzinfo=UTC)


def review_time(row: dict) -> int | None:
    value = row.get("timestamp_created")
    return value if type(value) is int and value > 0 else None


def temporal_sample(rows: list[dict], annotated: set[tuple[int, str]]) -> tuple[dict, list[dict], dict]:
    latest = max((value for row in rows if (value := review_time(row)) is not None), default=None)
    if latest is None:
        exclusions = [{"app_id": row["app_id"], "review_id": row["review_id"],
                       "reason": "missing_timestamp"} for row in rows]
        return {name: [] for name in PERIODS}, exclusions, {"periods": {}, "games": []}
    anchor = datetime.fromtimestamp(latest, UTC)
    boundaries = [month_boundary(anchor, offset) for offset in (2 * MONTHS, MONTHS, 0)]
    start, boundary, end = [int(value.timestamp()) for value in boundaries]
    windows = {name: {"start": left.date().isoformat(), "end_exclusive": right.date().isoformat()}
               for name, left, right in zip(PERIODS, boundaries[:2], boundaries[1:], strict=True)}
    annotated_texts = {duplicate_text_key(row["review_text"]) for row in rows if review_key(row) in annotated}
    exclusions, eligible = [], {name: [] for name in PERIODS}
    for row in rows:
        time = review_time(row)
        if time is None:
            reason = "missing_timestamp"
        elif not start <= time < end:
            reason = "outside_periods"
        elif review_key(row) in annotated:
            reason = "supervised_split"
        elif duplicate_text_key(row["review_text"]) in annotated_texts:
            reason = "duplicate_of_supervised_review"
        else:
            name = "earlier" if time < boundary else "later"
            eligible[name].append(row)
            continue
        exclusions.append({"app_id": row["app_id"], "review_id": row["review_id"], "reason": reason})
    games = set.intersection(*({row["app_id"] for row in eligible[name]} for name in PERIODS))
    texts = Counter(duplicate_text_key(row["review_text"]) for period in eligible.values()
                    for row in period if row["app_id"] in games)
    for name in PERIODS:
        selected = []
        for row in eligible[name]:
            if row["app_id"] not in games:
                reason = "game_missing_in_other_period"
            elif texts[duplicate_text_key(row["review_text"])] > 1:
                reason = "repeated_review_text"
            else:
                selected.append(row)
                continue
            exclusions.append({"app_id": row["app_id"], "review_id": row["review_id"], "reason": reason})
        eligible[name] = selected
    games = set.intersection(*({row["app_id"] for row in eligible[name]} for name in PERIODS))
    for name in PERIODS:
        for row in eligible[name]:
            if row["app_id"] not in games:
                exclusions.append({"app_id": row["app_id"], "review_id": row["review_id"],
                                   "reason": "game_missing_after_deduplication"})
        eligible[name] = [row for row in eligible[name] if row["app_id"] in games]
    return eligible, exclusions, {"periods": windows, "games": sorted(games)}


def analyze_period(rows: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    classified = [classify_review(row, row["review_text"]) for row in rows]
    for saved, row in zip(rows, classified, strict=True):
        if (row["divergence"] != saved["recommendation_disagreement"]
                or (row["recommended"] is not None and row["situation"] != saved["situation"])
                or row["negative_aspects"] != saved["negative_aspects"]
                or saved["hidden_negative_thread"] != (
                    row["divergence"] == NEGATIVE_VOTE_DISAGREEMENT and bool(row["negative_aspects"]))):
            raise ValueError(f"P2-07 interpretation changed for review {review_key(row)}")
    known = [row for row in classified if row["recommended"] is not None]
    exclusive = Counter(row["situation"] for row in known)
    matching = Counter(code for row in known for code in (row["matching_situations"] or ["other"]))
    situations = [{"situation": code, "exclusive_reviews": exclusive[code],
                   "share_of_known": rate(exclusive[code], len(known)), "matching_reviews": matching[code],
                   "matching_share_of_known": rate(matching[code], len(known))} for code in SITUATIONS]
    return {
        "full": summarize_cohort(classified),
        "filtered": summarize_cohort([row for row in classified if row["included_by_informativeness"]]),
        "known_recommendation": len(known),
        "reverse_disagreements": sum(row["divergence"] == "negative_text_positive_vote" for row in classified),
    }, situations, association_tables(known)


def repeat_analysis(config: ExperimentConfig, *, run_id: str, experiment_c_run: str,
                    app_id: int | None = None) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    path, source = published_stage(config, "P2-07", run_id, experiment_c_run)
    scope_id = source["app_id"] if app_id is None else app_id
    review_hash = source["artifacts_sha256"]["reviews.jsonl"]
    reviews = read_checked(path / "reviews.jsonl", review_hash)
    if len(reviews) != source["cohorts"]["full"]["reviews"] or len({review_key(row) for row in reviews}) != len(reviews):
        raise ValueError("P2-07 review coverage differs from its manifest")
    lineage = source["source"]
    h2_path, h2 = published_stage(config, "P2-04", run_id, lineage["p2_04_run"])
    info_path, info = published_stage(config, "P2-02", run_id, lineage["p2_02"]["run"])
    if (file_hash(h2_path / "summary.json") != lineage["p2_04_summary_sha256"]
            or info["artifacts_sha256"]["predictions.jsonl"] != lineage["p2_02"]["predictions_sha256"]):
        raise ValueError("P2-04 or P2-02 does not match the P2-07 lineage")
    p1_11_path = config.results_dir / "sentiment" / run_id / validate_id(h2["source"]["p1_11_run"])
    doc_hash = h2["source"]["p1_11_splits_sha256"]
    info_hash = info["artifacts_sha256"]["splits.jsonl"]
    splits = read_checked(p1_11_path / "splits.jsonl", doc_hash) + read_checked(info_path / "splits.jsonl", info_hash)
    annotated = {review_key(row) for row in splits}
    fitted = {review_key(row) for row in splits if row["split"] in ("train", "validation")}
    fitting_cutoff = max((review_time(row) or 0 for row in reviews if review_key(row) in fitted), default=0)
    scope = [row for row in reviews if scope_id in (None, row["app_id"])]
    cohorts, excluded, selection = temporal_sample(scope, annotated)
    strictly_later = [row for row in scope if fitting_cutoff and (review_time(row) or 0) > fitting_cutoff
                      and review_key(row) not in annotated]

    comparison, situations, associations = {}, {}, {}
    examples, by_game = [], []
    for name, rows in cohorts.items():
        comparison[name], situations[name], associations[name] = analyze_period(rows)
        examples.extend({"period": name, **row} for row in evidence_examples(rows))
        groups = {}
        for row in rows:
            groups.setdefault(row["app_id"], []).append(row)
        by_game.extend({"period": name, "app_id": ident, **summarize_cohort(group)}
                       for ident, group in sorted(groups.items()))
    limits = []
    for name, counts in comparison.items():
        full = counts["full"]
        if not full["negative_vote_nonnegative_text"] or not 0 < full["negative_votes"] < counts["known_recommendation"]:
            limits.append(name)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-10" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-10", "status": "limited" if limits else "complete", "run_id": run_id, "app_id": scope_id,
        "created_at": now.isoformat(), "seed": source["seed"],
        "settings": {"timestamp_field": "timestamp_created", "period_months": MONTHS,
                     "anchor": "start_of_latest_month_in_snapshot_utc", "matched_games": True,
                     "exclude_supervised_splits": True},
        "selection": selection, "cohorts": comparison, "limited_periods": limits,
        "excluded": dict(Counter(row["reason"] for row in excluded)),
        "after_supervised_fit": {
            "latest_training_or_validation_utc": datetime.fromtimestamp(fitting_cutoff, UTC).isoformat() if fitting_cutoff else None,
            **summarize_cohort(strictly_later),
        },
        "source": {"p2_07_run": experiment_c_run, "p2_07_summary_sha256": file_hash(path / "summary.json"),
                   "p2_07_reviews_sha256": review_hash, "p1_11_splits_sha256": doc_hash,
                   "p2_02_splits_sha256": info_hash, "p2_07_lineage": lineage},
        "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa"),
                     "matplotlib": version("matplotlib"), "p2_07": source["versions"]},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("temporal.py", "temporal_report.py", "experiment_c.py", "h2.py")},
    }
    association_examples = [
        {"period": name, "aspect": result["aspect"], "example": representative(
            [row for row in cohorts[name] if row["recommended"] is False
             and result["aspect"] in row["negative_aspects"]],
            aspect=result["aspect"], sentiment="negative",
        )}
        for name in PERIODS for result in associations[name] if result["aspect_negative_with_negative_vote"]
    ]
    with publish_directory(directory) as pending:
        for name, rows in cohorts.items():
            folder = pending / name
            folder.mkdir()
            write_jsonl(folder / "reviews.jsonl", rows)
            write_jsonl(folder / "disagreements.jsonl", (row for row in rows if row["recommendation_disagreement"]))
            save_csv(folder / "situations.csv", situations[name])
            save_csv(folder / "associations.csv", associations[name], () if associations[name] else ("aspect",))
        write_jsonl(pending / "examples.jsonl", examples)
        write_jsonl(pending / "association_examples.jsonl", association_examples)
        write_jsonl(pending / "exclusions.jsonl", excluded)
        save_csv(pending / "by_game.csv", by_game, () if by_game else ("period", "app_id"))
        save_report(pending, summary, associations, examples, association_examples)
        summary["artifacts_sha256"] = {str(item.relative_to(pending)): file_hash(item)
                                       for item in sorted(pending.rglob("*")) if item.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-10 %s: %s, %d shared games, %d earlier and %d later reviews, %s", run_id, summary["status"],
                len(selection["games"]), comparison["earlier"]["full"]["reviews"],
                comparison["later"]["full"]["reviews"], directory)
    return directory, summary
