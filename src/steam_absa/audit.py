"""Audit a saved Steam corpus and prepare a traceable input for text analysis."""

import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from .artifacts import json_bytes, read_jsonl, write_bytes, write_jsonl
from .collect import locked, validate_id
from .config import ExperimentConfig


LOGGER = logging.getLogger(__name__)
MAX_PLAYTIME_MINUTES = 25 * 366 * 24 * 60
MAX_TIMESTAMP = 253402300799  # Last second representable by datetime.
SHINGLE_SIZE = 5
MIN_NEAR_DUPLICATE_WORDS = 10
NEAR_DUPLICATE_THRESHOLD = 0.85
MISSING_LANGUAGE = "unknown"


def load_raw_pages(data_dir: Path, run_id: str, pages: list[dict]) -> dict[str, list]:
    raw_dir = (data_dir / "raw" / "corpora" / run_id / "reviews").resolve()
    records = {}
    for page in pages:
        source = page["raw_page"]
        path = (data_dir / source).resolve()
        if not path.is_relative_to(raw_dir):
            raise ValueError(f"review page outside source run: {source}")
        body = path.read_bytes()
        if sha256(body).hexdigest() != page["sha256"]:
            raise ValueError(f"raw page checksum mismatch: {source}")
        rows = json.loads(body)["response"].get("reviews") or []
        if not isinstance(rows, list) or len(rows) != page["received"]:
            raise ValueError(f"raw page count differs from manifest: {source}")
        records[source] = rows
    return records


def source_ref(row: dict) -> dict:
    return {key: row.get(key) for key in ("app_id", "review_id", "raw_page", "raw_index")}


def language_label(row: dict) -> str:
    value = row.get("language")
    return value.strip().casefold() if isinstance(value, str) and value.strip() else MISSING_LANGUAGE


def duplicate_text_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def exclusion_reason(row: dict, language: str) -> str | None:
    app_id = row.get("app_id")
    review_id = row.get("review_id")
    if (
        type(app_id) is not int or app_id <= 0
        or not isinstance(review_id, str) or not re.fullmatch(r"[1-9][0-9]*", review_id)
    ):
        return "invalid_review_key"
    text = row.get("review_text")
    if not isinstance(text, str) or not any(not ch.isspace() and ch.isprintable() for ch in text):
        return "empty_or_invalid_review_text"
    if type(row.get("recommended")) is not bool:
        return "invalid_recommendation"
    reported_language = language_label(row)
    if language != "all" and reported_language != language:
        return "missing_language" if reported_language == MISSING_LANGUAGE else "unexpected_language"
    return None


def playtime_flags(raw: dict) -> list[str]:
    author = raw.get("author")
    if not isinstance(author, dict):
        author = {}
    issues = []
    for field in ("playtime_at_review", "playtime_forever"):
        value = author.get(field)
        if value is None:
            continue
        if type(value) is not int:
            issues.append(f"{field}_invalid_type")
        elif value < 0:
            issues.append(f"{field}_negative")
        elif value > MAX_PLAYTIME_MINUTES:
            issues.append(f"{field}_over_25_years")
    historical = author.get("playtime_at_review")
    lifetime = author.get("playtime_forever")
    if type(historical) is int and type(lifetime) is int and historical > lifetime >= 0:
        issues.append("playtime_at_review_exceeds_forever")
    return issues


def timestamp_flags(raw: dict) -> list[str]:
    created = raw.get("timestamp_created")
    updated = raw.get("timestamp_updated")
    issues = []
    for field, value in (("timestamp_created", created), ("timestamp_updated", updated)):
        if value is not None and (type(value) is not int or not 0 < value <= MAX_TIMESTAMP):
            issues.append(f"{field}_invalid")
    if type(created) is int and type(updated) is int and 0 < updated < created <= MAX_TIMESTAMP:
        issues.append("updated_before_created")
    return issues


def mostly_non_latin(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    if len(letters) < 20:
        return False
    latin = sum(unicodedata.name(character, "").startswith("LATIN ") for character in letters)
    return latin / len(letters) < 0.2


def word_shingles(text_key: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[^\W_]+", text_key)
    if len(words) < MIN_NEAR_DUPLICATE_WORDS:
        return set()
    return {tuple(words[index:index + SHINGLE_SIZE]) for index in range(len(words) - SHINGLE_SIZE + 1)}


class NearDuplicates:
    """Index shingle matches within a game, keeping only earlier accepted rows."""

    def __init__(self) -> None:
        self.postings = defaultdict(list)
        self.rows: list[tuple[str, int, str]] = []

    def add(self, review_id: str, text_key: str, shingles: set[tuple[str, ...]]) -> dict | None:
        if not shingles:
            return None
        intersections = Counter(index for shingle in shingles for index in self.postings[shingle])
        nearest = None
        nearest_score = 0.0
        for index in sorted(intersections):
            previous_id, size, previous_text = self.rows[index]
            if previous_text == text_key:
                continue
            shared = intersections[index]
            score = shared / (len(shingles) + size - shared)
            if score >= NEAR_DUPLICATE_THRESHOLD and score > nearest_score:
                nearest = previous_id
                nearest_score = score
        index = len(self.rows)
        self.rows.append((review_id, len(shingles), text_key))
        for shingle in shingles:
            self.postings[shingle].append(index)
        if nearest is None:
            return None
        return {"related_review_id": nearest, "jaccard": round(nearest_score, 4)}


def describe(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {"count": len(values), "min": min(values), "median": median(values), "max": max(values)}


def composition(rows: list[dict]) -> dict:
    recommended = Counter(
        str(row.get("recommended")).lower() if type(row.get("recommended")) is bool else "unknown"
        for row in rows
    )
    return {
        "reviews": len(rows),
        "games": len({row["app_id"] for row in rows if type(row.get("app_id")) is int}),
        "languages": dict(Counter(language_label(row) for row in rows)),
        "recommended": recommended["true"],
        "not_recommended": recommended["false"],
        "recommendation_unknown": recommended["unknown"],
    }


def audit_reviews(rows: list[dict], raw_pages: dict[str, list], language: str) -> tuple[list[dict], list[dict], list[dict], dict]:
    kept = []
    rejected = []
    warnings = []
    by_id = set()
    by_text = {}
    near = defaultdict(NearDuplicates)
    games_by_text = defaultdict(set)
    for row in rows:
        ref = source_ref(row)
        page = raw_pages.get(ref["raw_page"])
        index = ref["raw_index"]
        if page is None or type(index) is not int or not 0 <= index < len(page):
            raise ValueError(f"invalid source reference: {ref}")
        raw = page[index]
        if not isinstance(raw, dict):
            raise ValueError(f"normalized review points to a non-object source record: {ref}")

        issues = playtime_flags(raw) + timestamp_flags(raw)
        text = row.get("review_text")
        if language_label(row) == "english" and isinstance(text, str) and mostly_non_latin(text):
            issues.append("english_label_mostly_non_latin")
        for issue in issues:
            warnings.append({**ref, "issue": issue})
        reason = exclusion_reason(row, language)
        if reason is not None:
            rejected.append({**ref, "stage": "P1-04", "reason": reason})
            continue

        app_id = row["app_id"]
        review_id = row["review_id"]
        key = (app_id, review_id)
        text_key = duplicate_text_key(text)
        exact_key = (app_id, text_key, row["recommended"])
        if key in by_id:
            rejected.append({**ref, "stage": "P1-04", "reason": "duplicate_review_id"})
            continue
        by_id.add(key)
        if exact_key in by_text:
            rejected.append({
                **ref, "stage": "P1-04", "reason": "duplicate_text_same_game_and_recommendation",
                "related_review_id": by_text[exact_key],
            })
            continue

        other = by_text.get((app_id, text_key, not row["recommended"]))
        if other is not None:
            warnings.append({**ref, "issue": "same_text_opposite_recommendation", "related_review_id": other})
        by_text[exact_key] = review_id
        games_by_text[text_key].add(app_id)
        similar = near[app_id].add(review_id, text_key, word_shingles(text_key))
        if similar is not None:
            warnings.append({**ref, "issue": "near_duplicate_in_same_game", **similar})
        kept.append(row)

    checks = {
        "cross_game_exact_text_groups": sum(len(games) > 1 for games in games_by_text.values()),
        "warnings_by_reason": dict(Counter(row["issue"] for row in warnings)),
    }
    return kept, rejected, warnings, checks


def render_report(summary: dict) -> str:
    before = summary["input"]
    after = summary["eligible"]
    lines = [
        f"# Аудит корпуса {summary['run_id']} (P1-04)",
        "",
        f"Steam вернул {summary['received']} записей. В нормализованном корпусе "
        f"{before['reviews']} отзывов по {before['games']} играм. "
        f"В следующий этап передано {after['reviews']} отзывов по {after['games']} играм.",
        "",
        "| Показатель | В корпусе P1-03 | После аудита |",
        "|---|---:|---:|",
    ]
    for label, key in (("«Рекомендую»", "recommended"), ("«Не рекомендую»", "not_recommended")):
        values = []
        for dataset in (before, after):
            valid = dataset["recommended"] + dataset["not_recommended"]
            count = dataset[key]
            values.append(f"{count} ({count / valid:.1%})" if valid else str(count))
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    for language in sorted(before["languages"].keys() | after["languages"].keys()):
        lines.append(
            f"| Язык Steam `{language}` | {before['languages'].get(language, 0)} "
            f"| {after['languages'].get(language, 0)} |"
        )
    for field in ("playtime_at_review", "playtime_forever"):
        stats = summary["distributions"][field]
        lines.append(
            f"| Пропуски `{field}` | {before['reviews'] - stats['count']} | "
            f"{summary['missing_eligible'][field]} |"
        )
    lines += ["", "## Исключения", ""]
    reason_labels = {
        "missing_review_text": "Пустой или отсутствующий текст",
        "empty_or_invalid_review_text": "Пустой или некорректный текст",
        "duplicate_review_id": "Повтор идентификатора",
        "duplicate_text_same_game_and_recommendation": "Совпадение текста, игры и рекомендации",
        "unexpected_language": "Язык Steam отличается от языка корпуса",
        "missing_language": "Отсутствует язык Steam",
        "invalid_review_key": "Некорректный идентификатор",
        "invalid_recommendation": "Некорректная рекомендация",
    }
    for stage in ("P1-03", "P1-04"):
        counts = summary["excluded_by_stage"].get(stage, {})
        reasons = ", ".join(f"{reason_labels.get(reason, reason)} — {count}" for reason, count in sorted(counts.items()))
        suffix = f" ({reasons})" if reasons else ""
        lines.append(f"- {stage} — {sum(counts.values())}{suffix}.")
    lines += [
        "",
        "## Отметки для проверки",
        "",
        f"- Совпадающие тексты в разных играх — {summary['cross_game_exact_text_groups']} групп.",
    ]
    warning_labels = {
        "same_text_opposite_recommendation": "Одинаковый текст с противоположными рекомендациями",
        "playtime_at_review_exceeds_forever": "Время на момент отзыва больше общего времени",
        "english_label_mostly_non_latin": "Метка `english` при преобладании нелатинских букв",
        "updated_before_created": "Дата изменения раньше даты создания",
    }
    warning_counts = {"near_duplicate_in_same_game": 0, **summary["warnings_by_reason"]}
    near_count = warning_counts.pop("near_duplicate_in_same_game")
    lines.append(f"- Близкие повторы в одной игре — {near_count}.")
    for reason, count in sorted(warning_counts.items()):
        lines.append(f"- {warning_labels.get(reason, reason)} — {count}.")
    lines += [
        "",
        "Близкие и межигровые повторы, расхождения в игровом времени и письме отмечены для проверки. "
        "Язык в таблице взят из метаданных Steam. Проверка письма ищет преимущественно нелатинские "
        "тексты среди записей с меткой `english`.",
        "",
        "Файлы для проверки — [журнал исключений](exclusions.jsonl), "
        "[журнал отметок](warnings.jsonl) и [сводка](summary.json).",
    ]
    return "\n".join(lines) + "\n"


def audit_corpus(
    config: ExperimentConfig, *, run_id: str, app_id: int | None = None,
) -> dict:
    run_id = validate_id(run_id)
    source = config.data_dir / "normalized" / run_id
    source_summary = json.loads((source / "summary.json").read_bytes())
    settings = source_summary["settings"]
    if app_id is not None and settings.get("app_id") != app_id:
        raise ValueError(f"{run_id} was not collected for App ID {app_id}")
    review_bytes = (source / "reviews.jsonl").read_bytes()
    source_hash = sha256(review_bytes).hexdigest()
    if source_hash != source_summary["reviews_sha256"]:
        raise ValueError(f"normalized corpus checksum mismatch: {source}")
    rows = read_jsonl(source / "reviews.jsonl", content=review_bytes)
    prior = [{**row, "stage": "P1-03"} for row in read_jsonl(source / "exclusions.jsonl")]
    pages = read_jsonl(source / "review_pages.jsonl")
    received = source_summary["received"]
    if len(rows) + len(prior) != received or sum(page["received"] for page in pages) != received:
        raise ValueError(f"inconsistent source counts: {source}")
    raw_pages = load_raw_pages(config.data_dir, run_id, pages)
    language = settings["language"].casefold()
    kept, rejected, warnings, checks = audit_reviews(rows, raw_pages, language)
    exclusions = prior + rejected
    counts = defaultdict(Counter)
    for row in exclusions:
        counts[row["stage"]][row["reason"]] += 1
    fields = ("playtime_at_review", "playtime_forever", "timestamp_created", "timestamp_updated")
    output = config.data_dir / "audited" / run_id / "reviews.jsonl"
    report_dir = config.results_dir / "audit" / run_id
    audited_bytes = b"".join(json_bytes(row) for row in kept)
    summary = {
        "run_id": run_id,
        "source_sha256": source_hash,
        "audited_reviews_sha256": sha256(audited_bytes).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "settings": {
            "language": language,
            "seed": settings["seed"],
            "max_playtime_minutes": MAX_PLAYTIME_MINUTES,
            "near_duplicate_min_words": MIN_NEAR_DUPLICATE_WORDS,
            "near_duplicate_shingle_words": SHINGLE_SIZE,
            "near_duplicate_jaccard_threshold": NEAR_DUPLICATE_THRESHOLD,
        },
        "received": received,
        "input": composition(rows),
        "eligible": composition(kept),
        "excluded_by_stage": {stage: dict(reasons) for stage, reasons in counts.items()},
        "distributions": {
            **{field: describe([row[field] for row in rows if type(row.get(field)) is int]) for field in fields},
            "review_length_characters": describe([len(row["review_text"]) for row in rows if isinstance(row.get("review_text"), str)]),
        },
        "missing_eligible": {field: sum(row.get(field) is None for row in kept) for field in fields},
        **checks,
    }
    with locked(report_dir):
        write_bytes(output, audited_bytes)
        write_jsonl(report_dir / "exclusions.jsonl", exclusions)
        write_jsonl(report_dir / "warnings.jsonl", warnings)
        write_bytes(report_dir / "summary.json", json_bytes(summary))
        write_bytes(report_dir / "report.md", render_report(summary).encode())
    LOGGER.info("Audit %s: %d of %d normalized reviews eligible; report in %s",
                run_id, len(kept), len(rows), report_dir / "report.md")
    return summary
