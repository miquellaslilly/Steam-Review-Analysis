"""Publish explicit P1-14 targets with their locations in unchanged review text."""

import json
import logging
import platform
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .evidence import ReviewText
from .target_rules import target_spans


LOGGER = logging.getLogger(__name__)
COMMON_FIELDS = ("app_id", "review_id", "segment_id", "segment_number", "raw_page", "raw_index", "cluster_id",
                 "recommended", "document_sentiment", "segment_sentiment", "split")


def target_rows(predictions: list[dict], reviews: dict[tuple[int, str], dict], stats: Counter,
                by_aspect: dict[str, Counter], app_id: int | None = None) -> Iterator[dict]:
    @lru_cache(maxsize=24)
    def mapped_review(key: tuple[int, str]) -> ReviewText:
        return ReviewText(reviews[key])

    seen = set()
    for row in predictions:
        key, segment = review_key(row), row["segment_id"]
        if app_id is not None and key[0] != app_id:
            continue
        if key not in reviews or segment in seen:
            raise ValueError(f"P1-12 has a missing review or repeated segment: {segment}")
        seen.add(segment)
        stats["segments"] += 1
        if not row["aspects"]:
            continue
        text = mapped_review(key)
        sentence_left, sentence_right = text.checked_evidence(row, segment)
        common = {field: row[field] for field in COMMON_FIELDS}
        for index, aspect in enumerate(row["aspects"], start=1):
            left, right = text.checked_evidence(aspect, segment)
            if not sentence_left <= left < right <= sentence_right:
                raise ValueError(f"P1-12 aspect quote falls outside its sentence for {segment}")
            first, last = text.cleaned_span(left, right)
            if first >= last:
                raise ValueError(f"P1-12 quote cannot be mapped to the cleaned text for {segment}")
            name = aspect["aspect"]
            spans = target_spans(text.cleaned[first:last], name)
            record = {**common, **aspect, "aspect_index": index}
            stats["aspect_ratings"] += 1
            by_aspect[name]["ratings"] += 1
            if not spans:
                stats["ratings_without_target"] += 1
                yield {**record, "target": None, "target_start_char": None, "target_end_char": None,
                       "target_method": None}
                continue
            stats["ratings_with_target"] += 1
            by_aspect[name]["with_target"] += 1
            for span in spans:
                start, end = text.source_span(first + span.start, first + span.end)
                stats["target_mentions"] += 1
                by_aspect[name]["target_mentions"] += 1
                yield {**record, "target": text.original[start:end], "target_start_char": start, "target_end_char": end,
                       "target_method": span.method}


def render_report(summary: dict) -> str:
    counts = summary["counts"]
    lines = [
        "# Объекты оценки (P1-14)", "",
        f"Проверено {counts['aspect_ratings']} аспектных оценок из прогона `{summary['source']['p1_12_run']}`. "
        f"В {counts['ratings_with_target']} оценках найден объект, всего {counts['target_mentions']} упоминаний. "
        f"У {counts['ratings_without_target']} оценок поле `target` пустое.",
        "", "| Аспект | Оценки | С объектом | Упоминания объектов |", "| --- | ---: | ---: | ---: |",
    ]
    for name, row in sorted(summary["by_aspect"].items(), key=lambda item: (-item[1]["ratings"], item[0])):
        label = name.replace("|", "\\|")
        lines.append(f"| {label} | {row['ratings']} | {row['with_target']} | {row['target_mentions']} |")
    lines.extend([
        "", "В `targets.jsonl` у каждой строки есть идентификатор фразы, индекс аспектной оценки, "
        "тональность, объект и исходная цитата. Несколько объектов одной оценки сохранены отдельными строками.",
        "", "Правила ищут игровые механики, конкретные режимы, пронумерованные элементы и имена с указанием роли "
        "в пределах цитаты P1-12. Неизвестные названия и отсылки могут оставаться без объекта. "
        "Эталонных меток объектов в P1-07 пока нет, поэтому числа в таблице показывают покрытие правил.", "",
    ])
    return "\n".join(lines)


def extract_targets(config: ExperimentConfig, *, run_id: str, prediction_run: str,
                    app_id: int | None = None) -> tuple[Path, dict]:
    run_id, prediction_run = validate_id(run_id), validate_id(prediction_run)
    prediction_dir = config.results_dir / "predictions" / run_id / prediction_run
    source = json.loads((prediction_dir / "summary.json").read_bytes())
    if source["stage"] != "P1-12" or source["run_id"] != run_id:
        raise ValueError("the selected input is not a P1-12 run for this corpus")
    prediction_hash = source["artifacts_sha256"]["segments.jsonl"]
    predictions = read_checked(prediction_dir / "segments.jsonl", prediction_hash)
    source_hash = source["source"]["reviews_sha256"]
    reviews = read_checked(config.data_dir / "processed" / run_id / "reviews.jsonl", source_hash)
    keys = {review_key(row): row for row in reviews}
    if len(keys) != len(reviews) or len(predictions) != source["corpus"]["segments"]:
        raise ValueError("inconsistent P1-12 corpus counts")
    if app_id is not None and not any(row["app_id"] == app_id for row in reviews):
        raise ValueError(f"App ID {app_id} does not belong to {run_id}")
    stats = Counter(dict.fromkeys(("segments", "aspect_ratings", "ratings_with_target", "ratings_without_target", "target_mentions"), 0))
    by_aspect = defaultdict(Counter)
    now = datetime.now(UTC)
    parent = config.results_dir / "targets" / run_id
    destination = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(destination) as pending:
        output = pending / "targets.jsonl"
        write_jsonl(output, target_rows(predictions, keys, stats, by_aspect, app_id))
        if app_id is None and stats["aspect_ratings"] != source["corpus"]["aspect_ratings"]:
            raise ValueError("P1-12 aspect rating count does not match its summary")
        summary = {
            "stage": "P1-14", "created_at": now.isoformat(), "run_id": run_id, "app_id": app_id,
            "method": "explicit_aspect_target_rules", "language": "english", "seed": config.seed,
            "source": {"p1_12_run": prediction_run, "segments_sha256": prediction_hash, "reviews_sha256": source_hash},
            "counts": dict(stats), "by_aspect": {name: {field: counts[field] for field in ("ratings", "with_target", "target_mentions")}
                                                for name, counts in by_aspect.items()},
            "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa")},
            "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
                "artifacts.py", "evidence.py", "targets.py", "target_rules.py", "preprocess.py",
            )},
            "targets_sha256": file_hash(output),
        }
        write_bytes(pending / "summary.json", json_bytes(summary))
        write_bytes(pending / "report.md", render_report(summary).encode())
        write_bytes(pending / "run.log", f"{summary['created_at']} P1-14 {run_id} {stats}\n".encode())
    LOGGER.info("P1-14 %s: %d ratings, %d with targets, %d mentions in %s", run_id, stats["aspect_ratings"],
                stats["ratings_with_target"], stats["target_mentions"], destination)
    return destination, summary
