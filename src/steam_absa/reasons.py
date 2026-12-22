"""Join explicit causes to P1-14 assessments and publish review-level records."""

import json
import logging
import platform
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .evidence import ReviewText
from .reason_rules import RECOMMENDATION, ReasonSpan, aspect_cues, reason_spans


LOGGER = logging.getLogger(__name__)
ASSESSMENT_FIELDS = ("aspect", "aspect_index", "aspect_sentiment", "aspect_confidence",
                     "aspect_sentiment_confidence", "segment_id", "segment_number", "segment_sentiment",
                     "evidence", "evidence_start_char", "evidence_end_char", "cluster_id")
TARGET_FIELDS = ("target", "target_start_char", "target_end_char", "target_method")


def group_assessments(rows: list[dict]) -> dict[str, list[list[dict]]]:
    groups = defaultdict(dict)
    for row in rows:
        groups[row["segment_id"]].setdefault(row["aspect_index"], []).append(row)
    return {key: [ratings[index] for index in sorted(ratings)] for key, ratings in groups.items()}


def raw_reason(span: ReasonSpan, text: ReviewText,
               segment_start: int, segment_id: str) -> dict:
    left, right = text.source_span(segment_start + span.start, segment_start + span.end)
    quote = text.quote(segment_start + span.evidence_start, segment_start + span.evidence_end)
    if not 0 <= quote["evidence_start_char"] <= left < right <= quote["evidence_end_char"] <= len(text.original):
        raise ValueError(f"cannot preserve an original reason quote for {segment_id}")
    return {"reason": text.original[left:right], "reason_start_char": left, "reason_end_char": right,
            **quote, "segment_id": segment_id, "reason_method": span.method}


def target_details(group: list[dict], original: str, evidence_left: int, evidence_right: int) -> list[dict]:
    targets = []
    seen = set()
    base = group[0]
    for row in group:
        if review_key(row) != review_key(base) or any(row.get(field) != base.get(field) for field in ASSESSMENT_FIELDS):
            raise ValueError(f"inconsistent P1-14 assessment {base['segment_id']}/{base['aspect_index']}")
        target = row["target"]
        start, end = row["target_start_char"], row["target_end_char"]
        if target is None:
            if len(group) != 1 or start is not None or end is not None:
                raise ValueError(f"inconsistent absent P1-14 target for {row['segment_id']}")
            continue
        if (type(start) is not int or type(end) is not int or not evidence_left <= start < end <= evidence_right
                or original[start:end] != target or (start, end) in seen):
            raise ValueError(f"P1-14 target does not match the aspect evidence for {row['segment_id']}")
        seen.add((start, end))
        targets.append({field: row[field] for field in TARGET_FIELDS})
    return targets


def link_reasons(text: str, spans: list[ReasonSpan], assessments: list[tuple[dict, int, int]]) -> list[list[ReasonSpan]]:
    links = [[] for _ in assessments]
    for span in spans:
        candidates = [i for i, (_, start, end) in enumerate(assessments)
                      if max(span.evidence_start, start) < min(span.evidence_end, end)]
        if not candidates:
            continue
        if span.aspect is not None:
            names = {span.aspect, "technical quality"} if span.aspect == "performance" else {span.aspect}
            candidates = [i for i in candidates if assessments[i][0]["aspect"] in names
                          and assessments[i][0]["aspect_sentiment"] == span.sentiment]
        else:
            names = (aspect_cues(text[span.effect_start:span.effect_end])
                     or aspect_cues(text[span.start:span.end]))
            if names:
                candidates = [i for i in candidates if assessments[i][0]["aspect"] in names]
            elif len({assessments[i][0]["aspect"] for i in candidates}) != 1:
                continue
        best_by_aspect = {}
        for i in candidates:
            rating, start, end = assessments[i]
            overlap = (max(0, min(span.effect_end, end) - max(span.effect_start, start)),
                       max(0, min(span.end, end) - max(span.start, start)))
            chosen = best_by_aspect.get(rating["aspect"])
            if chosen is None or overlap > chosen[0]:
                best_by_aspect[rating["aspect"]] = (overlap, i)
        for _, i in best_by_aspect.values():
            links[i].append(span)
    return links


def review_rows(
    prediction_reviews: list[dict], originals: dict[tuple[int, str], dict], segments_by_review: dict,
    groups: dict[str, list[list[dict]]], counts: Counter, coverage: dict[str, Counter],
) -> Iterator[dict]:
    for review in prediction_reviews:
        key = review_key(review)
        source = originals[key]
        source_text = ReviewText(source)
        if review["recommended"] is not source["recommended"]:
            raise ValueError(f"P1-12 review differs from the original corpus for {key}")
        recommended = review["recommended"]
        assessments = []
        recommendation = []
        for segment in segments_by_review[key]:
            identifier = segment["segment_id"]
            start, end = source_text.sentence_span(segment)
            text = segment["segment_text"]
            sentence_left, sentence_right = source_text.source_span(start, end)
            counts["segments"] += 1
            spans = reason_spans(text)
            recommendation.extend(raw_reason(span, source_text, start, identifier) for span in spans
                                  if span.aspect is None and RECOMMENDATION.search(text[span.effect_start:span.effect_end]))
            local = []
            for group in groups.get(identifier, ()):
                rating = group[0]
                if (review_key(rating) != key or rating["segment_number"] != segment["segment_number"]
                        or rating["recommended"] is not recommended
                        or rating["document_sentiment"] != review["document_sentiment"]):
                    raise ValueError(f"P1-14 assessment differs from the source review for {identifier}")
                raw_left, raw_right = source_text.checked_evidence(rating, identifier)
                if not sentence_left <= raw_left < raw_right <= sentence_right:
                    raise ValueError(f"P1-14 assessment quote falls outside the sentence for {identifier}")
                left, right = source_text.cleaned_span(raw_left, raw_right)
                current = {field: rating.get(field) for field in ASSESSMENT_FIELDS}
                current["targets"] = target_details(group, source_text.original, raw_left, raw_right)
                local.append((current, left - start, right - start))
            for (rating, _, _), related in zip(local, link_reasons(text, spans, local), strict=True):
                # Multiple rules can recognize the same exact wording. Keep it once per rating.
                unique = {(span.start, span.end): span for span in reversed(related)}
                reasons = [raw_reason(unique[key], source_text, start, identifier) for key in sorted(unique)]
                polarity = rating["aspect_sentiment"]
                rating.update(reasons=reasons, reason_status="expressed" if reasons else "not_expressed",
                              recommendation_conflict=polarity == ("negative" if recommended else "positive"))
                counts["aspect_ratings"] += 1
                counts["aspect_reasons"] += len(reasons)
                counts["ratings_with_reason"] += bool(reasons)
                counts["ratings_without_reason"] += not reasons
                coverage[rating["aspect"]]["ratings"] += 1
                coverage[rating["aspect"]]["with_reason"] += bool(reasons)
                assessments.append(rating)
        reasons_seen = {(item["reason_start_char"], item["reason_end_char"])
                        for item in recommendation + [reason for rating in assessments for reason in rating["reasons"]]}
        counts["reviews"] += 1
        counts["reviews_with_multiple_reasons"] += len(reasons_seen) > 1
        counts["unique_reasons"] += len(reasons_seen)
        counts["recommendation_reasons"] += len(recommendation)
        counts["reviews_with_recommendation_reason"] += bool(recommendation)
        yield {**review, "playtime_at_review": source.get("playtime_at_review"), "aspects": assessments,
               "recommendation_reasons": recommendation,
               "recommendation_reason_status": "expressed" if recommendation else "not_expressed",
               "contradiction": any(rating["recommendation_conflict"] for rating in assessments)}


def render_report(summary: dict) -> str:
    counts = summary["counts"]
    lines = [
        "# Причины оценок (P1-15)", "",
        f"Обработано {counts['reviews']} отзывов и {counts['aspect_ratings']} аспектных оценок. "
        f"В {counts['ratings_with_reason']} оценках найдены явные причины, "
        f"в {counts['ratings_without_reason']} указан статус «причина не выражена».",
        "", f"Сохранено {counts['aspect_reasons']} связей причины с аспектом и "
        f"{counts['recommendation_reasons']} связей с рекомендацией в тексте. "
        f"В {counts['reviews_with_multiple_reasons']} отзывах сохранено несколько причин.",
        "", "| Аспект | Оценки | С причиной |", "| --- | ---: | ---: |",
    ]
    for name, row in sorted(summary["by_aspect"].items(), key=lambda item: (-item[1]["ratings"], item[0])):
        label = name.replace("|", "\\|")
        lines.append(f"| {label} | {row['ratings']} | {row['with_reason']} |")
    lines.extend([
        "", "Каждая причина и цитата хранятся как дословные подстроки оригинального `review_text`. "
        "Указаны координаты текста, идентификатор предложения и правило извлечения.",
        "", "Правила ищут причинные конструкции и явно описанные детали в пределах предложения. "
        "Они могут пропускать другие формулировки и связи между предложениями. "
        "Ручных эталонных меток причин пока нет. Числа описывают покрытие правил.", "",
    ])
    return "\n".join(lines)


@dataclass(frozen=True)
class ReasonInputs:
    reviews: list[dict]
    originals: dict[tuple[int, str], dict]
    segments_by_review: dict[tuple[int, str], list[dict]]
    groups: dict[str, list[list[dict]]]
    scope: int | None
    target_summary: dict
    prediction_dir: Path
    prediction_summary: dict


def load_reason_inputs(config: ExperimentConfig, *, run_id: str, target_run: str,
                       app_id: int | None = None) -> ReasonInputs:
    run_id, target_run = validate_id(run_id), validate_id(target_run)
    target_dir = config.results_dir / "targets" / run_id / target_run
    target_summary = json.loads((target_dir / "summary.json").read_bytes())
    if target_summary["stage"] != "P1-14" or target_summary["run_id"] != run_id:
        raise ValueError("the selected input is not a P1-14 run for this corpus")
    source_app = target_summary["app_id"]
    if app_id is not None and source_app not in (None, app_id):
        raise ValueError(f"P1-14 input was filtered to App ID {source_app}")
    scope = app_id if app_id is not None else source_app
    target_hash = target_summary["targets_sha256"]
    targets = read_checked(target_dir / "targets.jsonl", target_hash)
    prediction_run = validate_id(target_summary["source"]["p1_12_run"])
    prediction_dir = config.results_dir / "predictions" / run_id / prediction_run
    prediction = json.loads((prediction_dir / "summary.json").read_bytes())
    source = prediction["source"]
    if (prediction["stage"] != "P1-12" or prediction["run_id"] != run_id
            or source["reviews_sha256"] != target_summary["source"]["reviews_sha256"]
            or prediction["artifacts_sha256"]["segments.jsonl"] != target_summary["source"]["segments_sha256"]):
        raise ValueError("P1-14 and P1-12 runs refer to different inputs")
    review_hash = prediction["artifacts_sha256"]["reviews.jsonl"]
    full_reviews = read_checked(prediction_dir / "reviews.jsonl", review_hash)
    reviews = [row for row in full_reviews if scope is None or row["app_id"] == scope]
    if not reviews:
        raise ValueError(f"there are no review predictions for App ID {scope} in {run_id}")
    processed = config.data_dir / "processed" / run_id
    original_rows = read_checked(processed / "reviews.jsonl", source["reviews_sha256"])
    originals = {review_key(row): row for row in original_rows}
    keys = {review_key(row) for row in reviews}
    if (len(originals) != len(original_rows) or len(keys) != len(reviews) or not keys <= originals.keys()
            or len(full_reviews) != prediction["corpus"]["reviews"]):
        raise ValueError("inconsistent P1-12 review predictions for the selected corpus")
    segments_by_review = defaultdict(list)
    segments = set()
    for row in read_checked(processed / "segments.jsonl", source["segments_sha256"]):
        key = review_key(row)
        if key in keys:
            if row["segment_id"] in segments:
                raise ValueError(f"duplicate P1-06 segment {row['segment_id']}")
            segments.add(row["segment_id"])
            segments_by_review[key].append(row)
    groups = group_assessments([row for row in targets if scope is None or row["app_id"] == scope])
    if not groups.keys() <= segments:
        raise ValueError("P1-14 contains ratings outside the selected P1-06 sentences")

    return ReasonInputs(reviews, originals, segments_by_review, groups, scope, target_summary, prediction_dir, prediction)


def extract_reasons(config: ExperimentConfig, *, run_id: str, target_run: str,
                    app_id: int | None = None) -> tuple[Path, dict]:
    run_id, target_run = validate_id(run_id), validate_id(target_run)
    inputs = load_reason_inputs(config, run_id=run_id, target_run=target_run, app_id=app_id)
    scope = inputs.scope
    target_summary, prediction = inputs.target_summary, inputs.prediction_summary
    source = prediction["source"]
    counts = Counter(dict.fromkeys(("reviews", "segments", "aspect_ratings", "ratings_with_reason", "ratings_without_reason",
                                    "aspect_reasons", "recommendation_reasons", "reviews_with_recommendation_reason",
                                    "unique_reasons", "reviews_with_multiple_reasons"), 0))
    coverage = defaultdict(Counter)
    now = datetime.now(UTC)
    parent = config.results_dir / "reasons" / run_id
    directory = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(directory) as pending:
        output = pending / "reviews.jsonl"
        write_jsonl(output, review_rows(inputs.reviews, inputs.originals, inputs.segments_by_review, inputs.groups,
                                        counts, coverage))
        if scope == target_summary["app_id"] and counts["aspect_ratings"] != target_summary["counts"]["aspect_ratings"]:
            raise ValueError("P1-14 aspect counts do not match its summary")
        summary = {
            "stage": "P1-15", "created_at": now.isoformat(), "run_id": run_id, "app_id": scope,
            "method": "explicit_causal_and_detail_rules", "language": "english", "seed": config.seed,
            "source": {"p1_14_run": target_run, "targets_sha256": target_summary["targets_sha256"],
                       "p1_12_run": target_summary["source"]["p1_12_run"],
                       "review_predictions_sha256": prediction["artifacts_sha256"]["reviews.jsonl"],
                       "reviews_sha256": source["reviews_sha256"],
                       "segments_sha256": source["segments_sha256"]},
            "counts": dict(counts), "by_aspect": {name: dict(value) for name, value in coverage.items()},
            "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa")},
            "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
                "artifacts.py", "evidence.py", "reasons.py", "reason_rules.py", "preprocess.py", "targets.py",
            )},
            "reviews_output_sha256": file_hash(output),
        }
        write_bytes(pending / "summary.json", json_bytes(summary))
        write_bytes(pending / "report.md", render_report(summary).encode())
        write_bytes(pending / "run.log", f"{summary['created_at']} P1-15 {run_id} {dict(counts)}\n".encode())
    LOGGER.info("P1-15 %s: %d reviews, %d aspect reasons, %d recommendation reasons in %s", run_id,
                counts["reviews"], counts["aspect_reasons"], counts["recommendation_reasons"], directory)
    return directory, summary
