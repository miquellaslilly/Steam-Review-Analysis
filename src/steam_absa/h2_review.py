"""Prepare the H2 evidence sample and import its review."""

import csv
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from hashlib import sha256
from html import escape
from io import BytesIO, StringIO
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig


LOGGER = logging.getLogger(__name__)
QUOTAS = {"situation_2": 20, "sole_negative": 10}
CHECK_FIELDS = ("aspect_present", "quote_present", "checked", "notes")
REFERENCE_FIELDS = ("case_id", "group", "app_id", "review_id", "segment_id", "aspect", "aspect_sentiment", "evidence")


def review_sample(rows: list[dict], originals: dict, fitted: set, seed: int,
                  choose_rating: Callable[[dict], dict | None]) -> list[dict]:
    remaining = sorted((row for row in rows if review_key(row) not in fitted), key=review_key)
    random.Random(seed).shuffle(remaining)
    s2 = [row for row in remaining if row["situation"] == "S2"]
    s2.sort(key=lambda row: not (row["divergence"] == "nonnegative_text_negative_vote" and row["negative_aspects"]))
    sole = [row for row in remaining if row["sole_negative_with_other_aspects"]]
    chosen_s2 = s2[:QUOTAS["situation_2"]]
    s2_keys = {review_key(row) for row in chosen_s2}
    chosen_sole = [row for row in sole if review_key(row) not in s2_keys][:QUOTAS["sole_negative"]]
    records = []
    for group, chosen in (("situation_2", chosen_s2), ("sole_negative", chosen_sole)):
        for row in chosen:
            rating = choose_rating(row)
            if rating is None:
                raise ValueError(f"manual review candidate has no aspect: {review_key(row)}")
            records.append({
                "case_id": f"{group}:{row['app_id']}:{row['review_id']}",
                "group": group, "app_id": row["app_id"], "review_id": row["review_id"],
                "segment_id": rating["segment_id"], "aspect": rating["aspect"],
                "aspect_sentiment": rating["aspect_sentiment"], "evidence": rating["evidence"],
                "recommended": row["recommended"], "document_sentiment": row["document_sentiment"],
                "negative_aspects": ", ".join(row["negative_aspects"]),
                "review_text": originals[review_key(row)]["review_text"],
                **dict.fromkeys(CHECK_FIELDS, ""),
            })
    return records


def spreadsheet_text(value: str) -> str:
    """Keep raw review text literal in CSVs opened by spreadsheet software."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def records_from_file(path: Path, content: bytes, *, accept_draft: bool = False) -> Iterator[dict]:
    required = set(REFERENCE_FIELDS + CHECK_FIELDS)
    if path.suffix.casefold() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(BytesIO(content), read_only=True, keep_links=False)
        try:
            sheet = "Черновик" if accept_draft else "Проверка"
            if sheet not in book.sheetnames:
                raise ValueError(f"the workbook must contain the sheet «{sheet}»")
            rows = iter(book[sheet].values)
            columns = next(rows, ())
            if not required <= set(columns):
                raise ValueError("the review worksheet is missing required columns")
            for row in rows:
                if any(value is not None for value in row):
                    yield dict(zip(columns, row, strict=True))
        finally:
            book.close()
    else:
        rows = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
        if not required <= set(rows.fieldnames or ()):
            raise ValueError("the review CSV is missing required columns")
        yield from rows


def import_judgments(sample: list[dict], rows: Iterator[dict]) -> list[dict]:
    by_id = {row["case_id"]: row for row in sample}
    results = {}
    seen = set()
    for row in rows:
        case = str(row["case_id"] or "")
        if case in seen or case not in by_id:
            raise ValueError(f"duplicate or unknown manual case {case!r}")
        source = by_id[case]
        for field in REFERENCE_FIELDS:
            if str(row[field] or "") not in (str(source[field]), spreadsheet_text(str(source[field]))):
                raise ValueError(f"sample {case} differs from the original in {field}")
        seen.add(case)
        flags = {key: str(row[key] or "").strip().casefold() for key in CHECK_FIELDS if key != "notes"}
        if flags["checked"] not in ("", "yes", "no"):
            raise ValueError(f"{case}: checked must be yes or no")
        if flags["checked"] != "yes":
            continue
        if any(flags[key] not in ("yes", "no") for key in ("aspect_present", "quote_present")):
            raise ValueError(f"{case}: a checked row requires both yes/no answers")
        results[case] = {**source, **flags, "notes": str(row.get("notes") or ""),
                         "parse_error": "no" in (flags["aspect_present"], flags["quote_present"])}
    return [results[row["case_id"]] for row in sample if row["case_id"] in results]


def table_text(value: str) -> str:
    return escape(" ".join(value.splitlines()), quote=False).replace("|", "&#124;")


def render_review_report(base: str, summary: dict, errors: list[dict]) -> str:
    analysis = base.partition("\n## Ручная проверка\n")[0].rstrip()
    analysis = analysis.replace("](situations.png)", "](../../situations.png)")
    counts = summary["checked"]
    group_errors = summary["errors"]
    if summary["review_source"] == "accepted_draft":
        status = "Карточка завершена по принятому предварительному просмотру." if summary["status"] == "complete" else (
            "Предварительный просмотр пока охватывает часть выборки."
        )
        provenance = "Статус отдельной ручной проверки — ожидает подтверждения."
    else:
        status = "Ручная проверка завершена." if summary["status"] == "complete" else "Ручная проверка продолжается."
        provenance = ""
    findings = summary["findings"]
    lines = [
        analysis, "", "## Проверка цитат и аспектов", "", status, provenance, "",
        "| Группа | Проверено | Требовалось | Ошибок |", "| --- | ---: | ---: | ---: |",
    ]
    for group, label in (("situation_2", "Ситуация 2"), ("sole_negative", "Один отрицательный аспект")):
        lines.append(f"| {label} | {counts.get(group, 0)} | {QUOTAS[group]} | {group_errors.get(group, 0)} |")
    lines += [
        "", f"Строк с расхождением по аспекту или тональности — {findings['aspect_mismatches']}. "
        f"Строк с несовпадением цитаты — {findings['quote_mismatches']}. Числа относятся к двум проверенным группам выборки.",
        "",
    ]
    if errors:
        lines += [
            "### Найденные ошибки", "",
            "| Фрагмент | Аспект | Тональность | Цитата | Комментарий |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in errors:
            lines.append(f"| `{row['segment_id']}` | {table_text(row['aspect'])} | {table_text(row['aspect_sentiment'])} | "
                         f"«{table_text(row['evidence'])}» | {table_text(row['notes']) or '—'} |")
        lines.append("")
    lines += ["[Ситуации](../../situations.csv) · [Сила связи](../../associations.csv) · "
              "[Расхождения с цитатами](../../disagreements.jsonl) · [Цитаты по каждому аспекту](../../association_quotes.jsonl) · "
              "[Проверенные строки](judgments.jsonl) · [Ошибки разбора](errors.jsonl)", ""]
    return "\n".join(lines)


def import_h2_review(config: ExperimentConfig, *, run_id: str, h2_run: str, file: Path,
                     accept_draft: bool = False) -> tuple[Path, dict]:
    run_id, h2_run = map(validate_id, (run_id, h2_run))
    parent = config.part2_results_dir / "p2-04" / run_id / h2_run
    meta = json.loads((parent / "summary.json").read_bytes())
    if meta["stage"] != "P2-04" or meta["run_id"] != run_id:
        raise ValueError("the selected run is not a P2-04 experiment for this corpus")
    sample_hash = meta["artifacts_sha256"]["review_sample.jsonl"]
    sample = read_checked(parent / "review_sample.jsonl", sample_hash)
    base = (parent / "report.md").read_bytes()
    report_hash = sha256(base).hexdigest()
    if report_hash != meta["artifacts_sha256"]["report.md"]:
        raise ValueError("the H2 report differs from the original run manifest")
    content = file.read_bytes()
    judged = import_judgments(sample, records_from_file(file, content, accept_draft=accept_draft))
    counts = Counter(row["group"] for row in judged)
    errors = [row for row in judged if row["parse_error"]]
    now = datetime.now(UTC)
    folder = "review" if accept_draft else "human-review"
    directory = parent / folder / now.strftime("%Y%m%dT%H%M%S%fZ")
    complete = all(counts[group] >= required for group, required in QUOTAS.items())
    summary = {"stage": "P2-04", "run_id": run_id, "h2_run": h2_run, "created_at": now.isoformat(),
               "status": "complete" if complete else "pending",
               "review_source": "accepted_draft" if accept_draft else "human",
               "human_review_complete": complete and not accept_draft,
               "checked": dict(counts), "errors": dict(Counter(row["group"] for row in errors)),
               "findings": {"aspect_mismatches": sum(row["aspect_present"] == "no" for row in judged),
                            "quote_mismatches": sum(row["quote_present"] == "no" for row in judged)},
               "requirements": QUOTAS, "source_file": file.name, "source_sha256": sha256(content).hexdigest(),
               "sample_sha256": sample_hash, "report_before_review_sha256": report_hash}
    with publish_directory(directory) as pending:
        write_jsonl(pending / "judgments.jsonl", judged)
        write_jsonl(pending / "errors.jsonl", errors)
        write_bytes(pending / "report.md", render_review_report(base.decode(), summary, errors).encode())
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-04 review %s: %d checked, %d errors, %s (%s)",
                run_id, len(judged), len(errors), directory, summary["status"])
    return directory, summary
