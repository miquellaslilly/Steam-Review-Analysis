"""Compare existing aspect, sentiment and reason predictions across playtime groups."""

import csv
import json
import logging
import platform
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig, INFORMATIVENESS_CLASSES
from .playtime_report import save_report


LOGGER = logging.getLogger(__name__)
TIME_FIELD = "playtime_at_review"
TONE_LABELS = ("positive", "neutral", "negative")
TECHNICAL_ASPECTS = {"performance", "technical quality"}


def has_minutes(value: object) -> bool:
    return type(value) is int and value >= 0


def time_group(minutes: int, boundaries_hours: tuple[int, ...]) -> int:
    """The last finite interval includes its upper edge. Other right edges are open."""
    boundaries = tuple(hours * 60 for hours in boundaries_hours)
    return bisect_right(boundaries, minutes) - (minutes == boundaries[-1])


def group_labels(boundaries: tuple[int, ...]) -> list[str]:
    finite = [f"[{left}, {right}{']' if right == boundaries[-1] else ')'}"
              for left, right in zip((0, *boundaries[:-1]), boundaries, strict=True)]
    return [*finite, f">{boundaries[-1]}", "Время неизвестно"]


def load_predictions(config: ExperimentConfig, run_id: str, reason_run: str,
                     app_id: int | None) -> tuple[list[dict], dict, dict, int | None]:
    path = config.results_dir / "reasons" / run_id / reason_run
    meta = json.loads((path / "summary.json").read_bytes())
    if (meta["stage"] != "P1-15" or meta["run_id"] != run_id
            or (app_id is not None and meta["app_id"] not in (None, app_id))):
        raise ValueError("P1-15 results do not match the selected corpus or App ID")
    scope = app_id if app_id is not None else meta["app_id"]
    reviews = read_checked(path / "reviews.jsonl", meta["reviews_output_sha256"])
    originals = read_checked(config.data_dir / "processed" / run_id / "reviews.jsonl", meta["source"]["reviews_sha256"])
    source_rows = [row for row in originals if scope in (None, row["app_id"])]
    source = {review_key(row): row for row in source_rows}
    selected = [row for row in reviews if scope in (None, row["app_id"])]
    if (not selected or len(source_rows) != len(source) or len(selected) != len(source)
            or len(reviews) != meta["counts"]["reviews"] or {review_key(row) for row in selected} != source.keys()):
        raise ValueError("P1-15 predictions must cover each processed review exactly once")
    for row in selected:
        original = source[review_key(row)]
        if (row["recommended"] is not original["recommended"] or row[TIME_FIELD] != original.get(TIME_FIELD)
                or row["document_sentiment"] not in (*TONE_LABELS, None)
                or any(item["aspect_sentiment"] not in TONE_LABELS for item in row["aspects"])):
            raise ValueError(f"inconsistent source or ratings for {review_key(row)}")
    return selected, source, meta, scope


def load_informativeness(config: ExperimentConfig, run_id: str, version_id: str,
                         source: dict, source_hash: str, app_id: int | None) -> tuple[dict, dict]:
    path = config.part2_results_dir / "p2-02" / run_id / validate_id(version_id)
    meta = json.loads((path / "summary.json").read_bytes())
    if (meta["stage"] != "P2-02" or meta["run_id"] != run_id or meta["app_id"] not in (None, app_id)
            or meta["source"]["processed_reviews_sha256"] != source_hash):
        raise ValueError("P2-02 predictions refer to a different processed corpus")
    digest = meta["artifacts_sha256"]["predictions.jsonl"]
    rows = [row for row in read_checked(path / "predictions.jsonl", digest)
            if app_id in (None, row["app_id"])]
    predictions = {review_key(row): row for row in rows}
    if (predictions.keys() != source.keys() or len(rows) != len(predictions)
            or any(row["informativeness"] not in INFORMATIVENESS_CLASSES for row in predictions.values())):
        raise ValueError("P2-02 labels do not cover the selected reviews")
    return predictions, {"run": version_id, "predictions_sha256": digest, "model": meta["selected_model"],
                         "selection_sha256": meta["artifacts_sha256"].get("selection.jsonl"),
                         "included_classes": meta.get("settings", {}).get("included_classes")}


def reason_rows(row: dict, group: str) -> list[dict]:
    entries = [(rating["aspect"], rating["aspect_sentiment"], reason)
               for rating in row["aspects"] for reason in rating["reasons"]]
    entries += [(None, None, reason) for reason in row["recommendation_reasons"]]
    unique = {}
    for aspect, tone, reason in entries:
        key = (aspect, tone, reason["reason_start_char"], reason["reason_end_char"])
        unique.setdefault(key, {**reason, "group": group, "app_id": row["app_id"], "review_id": row["review_id"],
                                "aspect": aspect, "aspect_sentiment": tone, "recommended": row["recommended"]})
    return list(unique.values())


def share(count: int, total: int) -> float | None:
    return count / total if total else None


def summarize_groups(grouped: dict[str, list[dict]], reasons: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    reason_groups = defaultdict(list)
    for row in reasons:
        reason_groups[row["group"]].append(row)
    names = sorted({item["aspect"] for rows in grouped.values() for row in rows for item in row["aspects"]})
    groups, aspects, reason_counts = [], [], []
    for group, rows in grouped.items():
        total = len(rows)
        document = Counter(row["document_sentiment"] for row in rows)
        info = Counter(row["informativeness"] for row in rows)
        recommendations = Counter(row["recommended"] for row in rows)
        mentions, ratings = Counter(), Counter()
        for row in rows:
            local = {(item["aspect"], item["aspect_sentiment"]) for item in row["aspects"]}
            mentions.update((aspect, "any") for aspect in {aspect for aspect, _ in local})
            mentions.update(local)
            ratings.update((item["aspect"], item["aspect_sentiment"]) for item in row["aspects"])
        found = reason_groups[group]
        negative_reviews = {review_key(item) for item in found if item["aspect_sentiment"] == "negative"}
        reason_reviews = {review_key(item) for item in found if item["aspect"] is not None}
        vote_reason_reviews = {review_key(item) for item in found if item["aspect"] is None}
        technical = sum(any(item["aspect"] in TECHNICAL_ASPECTS and item["aspect_sentiment"] == "negative"
                            for item in row["aspects"]) for row in rows)
        groups.append({
            "group": group, "reviews": total, "games": len({row["app_id"] for row in rows}),
            **{f"document_{tone}": document[tone] for tone in TONE_LABELS},
            **{f"document_{tone}_share": share(document[tone], total) for tone in TONE_LABELS},
            "document_unscored": document[None], "recommended": recommendations[True],
            "not_recommended": recommendations[False], "recommendation_unknown": recommendations[None],
            "not_recommended_share_known": share(recommendations[False], recommendations[True] + recommendations[False]),
            "reviews_with_aspect": sum(bool(row["aspects"]) for row in rows),
            "gameplay_reviews": mentions["gameplay", "any"], "gameplay_share": share(mentions["gameplay", "any"], total),
            "technical_problem_reviews": technical, "technical_problem_share": share(technical, total),
            **{f"informativeness_{label}": info[label] for label in INFORMATIVENESS_CLASSES},
            **{f"informativeness_{label}_share": share(info[label], total) for label in INFORMATIVENESS_CLASSES},
            "informativeness_unknown": info[None], "reviews_with_aspect_reason": len(reason_reviews),
            "aspect_reason_share": share(len(reason_reviews), total),
            "reviews_with_negative_aspect_reason": len(negative_reviews),
            "negative_aspect_reason_share": share(len(negative_reviews), total),
            "reviews_with_recommendation_reason": len(vote_reason_reviews),
        })
        for name in names:
            count = mentions[name, "any"]
            aspects.append({
                "group": group, "aspect": name, "group_reviews": total, "reviews": count, "share": share(count, total),
                **{f"reviews_{tone}": mentions[name, tone] for tone in TONE_LABELS},
                **{f"ratings_{tone}": ratings[name, tone] for tone in TONE_LABELS},
            })
        by_category = defaultdict(set)
        by_count = Counter()
        for item in found:
            key = (item["aspect"] or "", item["aspect_sentiment"] or "", item["reason_method"])
            by_category[key].add(review_key(item))
            by_count[key] += 1
        for (aspect, tone, method), reviews in sorted(by_category.items()):
            reason_counts.append({
                "group": group, "kind": "aspect" if aspect else "recommendation",
                "aspect": aspect, "aspect_sentiment": tone, "reason_method": method,
                "group_reviews": total, "reviews": len(reviews), "share": share(len(reviews), total),
                "distinct_reason_spans": by_count[aspect, tone, method],
            })
    return groups, aspects, reason_counts


def save_table(path: Path, records: list[dict], headers: tuple[str, ...] = ()) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]) if records else headers)
        writer.writeheader()
        writer.writerows(records)


def analyze_playtime(config: ExperimentConfig, *, run_id: str, reason_run: str,
                     informativeness_run: str | None = None, app_id: int | None = None) -> tuple[Path, dict]:
    run_id, reason_run = map(validate_id, (run_id, reason_run))
    rows, originals, upstream, scope = load_predictions(config, run_id, reason_run, app_id)
    source_hash = upstream["source"]["reviews_sha256"]
    info, info_source = ({}, None) if informativeness_run is None else load_informativeness(
        config, run_id, informativeness_run, originals, source_hash, scope,
    )
    boundaries = config.playtime_boundaries_hours
    labels = group_labels(boundaries)
    grouped = {label: [] for label in labels}
    assignments, reasons = [], []
    for row in rows:
        key = review_key(row)
        original = originals[key]
        minutes = original.get(TIME_FIELD)
        lifetime = original.get("playtime_forever")
        problem = None
        if not has_minutes(minutes):
            problem = "missing_playtime_at_review" if minutes is None else "invalid_playtime_at_review"
        elif has_minutes(lifetime) and minutes > lifetime:
            problem = "playtime_at_review_exceeds_forever"
        label = labels[time_group(minutes, boundaries)] if has_minutes(minutes) else labels[-1]
        informativeness = info.get(key, {}).get("informativeness")
        grouped[label].append({**row, "informativeness": informativeness})
        assignments.append({"app_id": key[0], "review_id": key[1], "group": label, TIME_FIELD: minutes,
                            "playtime_forever": lifetime, "time_issue": problem, "informativeness": informativeness,
                            "document_sentiment": row["document_sentiment"], "recommended": row["recommended"]})
        reasons.extend(reason_rows(row, label))
    groups, aspects, reason_counts = summarize_groups(grouped, reasons)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-05" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-05", "status": "complete", "run_id": run_id, "app_id": scope, "created_at": now.isoformat(),
        "seed": config.seed, "time_field": TIME_FIELD, "source_unit": "minutes", "boundaries_hours": boundaries,
        "last_upper_inclusive": True, "total_reviews": len(rows),
        "known_playtime": len(rows) - len(grouped[labels[-1]]), "unknown_playtime": len(grouped[labels[-1]]),
        "time_issues": dict(Counter(row["time_issue"] for row in assignments if row["time_issue"])),
        "source": {"p1_15_run": reason_run, "p1_15_reviews_sha256": upstream["reviews_output_sha256"],
                   "p1_lineage": upstream["source"], "p2_02": info_source},
        "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa"),
                     "matplotlib": version("matplotlib"), "p1_15": upstream["versions"]},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("playtime.py", "playtime_report.py", "config.py")},
        "groups": groups,
    }
    with publish_directory(directory) as pending:
        save_table(pending / "groups.csv", groups)
        save_table(pending / "aspects.csv", aspects, (
            "group", "aspect", "group_reviews", "reviews", "share",
            *(f"reviews_{tone}" for tone in TONE_LABELS), *(f"ratings_{tone}" for tone in TONE_LABELS),
        ))
        save_table(pending / "reason_counts.csv", reason_counts, (
            "group", "kind", "aspect", "aspect_sentiment", "reason_method", "group_reviews",
            "reviews", "share", "distinct_reason_spans",
        ))
        write_jsonl(pending / "review_groups.jsonl", assignments)
        write_jsonl(pending / "reasons.jsonl", reasons)
        write_jsonl(pending / "time_issues.jsonl", (row for row in assignments if row["time_issue"]))
        save_report(pending, summary, aspects, reasons)
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-05 %s: %d reviews with known playtime, %d unknown, %s",
                run_id, summary["known_playtime"], summary["unknown_playtime"], directory)
    return directory, summary
