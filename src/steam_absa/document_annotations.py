"""Read confirmed document labels from the P1-07 workbook."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from .artifacts import read_jsonl
from .audit import NearDuplicates, duplicate_text_key, word_shingles


DOCUMENT_LABELS = ("negative", "neutral", "positive")
REVIEW_COLUMNS = ("app_id", "review_id", "checked", "document_sentiment")


@dataclass(frozen=True)
class LabeledReview:
    app_id: int
    review_id: str
    text: str
    sentiment: str


def identifier(value: object, sheet_row: int, field: str) -> str:
    if type(value) is int and value > 0:
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value.strip()):
        return value.strip()
    raise ValueError(f"invalid {field} in the Reviews sheet, row {sheet_row}")


def workbook_review_rows(content: bytes, sample: dict[str, dict], columns: tuple[str, ...]) -> dict[str, dict]:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        book = load_workbook(BytesIO(content), read_only=True, keep_links=False)
    except (BadZipFile, InvalidFileException) as error:
        raise ValueError("expected a readable .xlsx annotation workbook") from error
    try:
        if "Отзывы" not in book.sheetnames:
            raise ValueError("annotation workbook must contain the sheet «Отзывы»")
        rows = enumerate(book["Отзывы"].values, start=1)
        for _, row in rows:
            if all(column in row for column in columns):
                positions = {column: row.index(column) for column in columns}
                break
        else:
            raise ValueError(f"missing Reviews sheet headers: {', '.join(columns)}")

        entries = {}
        for line, row in rows:
            fields = {column: row[index] for column, index in positions.items()}
            if all(value is None for value in fields.values()):
                continue
            review_id = identifier(fields["review_id"], line, "review_id")
            app_id = int(identifier(fields["app_id"], line, "app_id"))
            if review_id not in sample or sample[review_id]["app_id"] != app_id:
                raise ValueError(f"annotation outside the fixed P1-07 sample: {app_id}/{review_id}")
            if review_id in entries:
                raise ValueError(f"duplicate review_id in the Reviews sheet: {review_id}")
            fields["checked"] = str(fields["checked"] or "").strip().casefold()
            entries[review_id] = fields
        return entries
    finally:
        book.close()


def workbook_labels(content: bytes, sample: dict[str, dict]) -> dict[str, tuple[str, str]]:
    labels = {}
    for review_id, row in workbook_review_rows(content, sample, REVIEW_COLUMNS).items():
        checked = row["checked"]
        sentiment = str(row["document_sentiment"] or "").strip().casefold()
        if checked == "yes" and sentiment not in DOCUMENT_LABELS:
            raise ValueError(f"invalid confirmed document_sentiment for {review_id}: {sentiment!r}")
        labels[review_id] = (checked, sentiment)
    return labels


def read_review_sample(directory: Path, *, run_id: str) -> tuple[dict[str, dict], dict, str]:
    summary = json.loads((directory / "sample_summary.json").read_bytes())
    source = directory / "sample_reviews.jsonl"
    source_bytes = source.read_bytes()
    rows = read_jsonl(source, content=source_bytes)
    sample = {row["review_id"]: row for row in rows}
    if (summary["stage"] != "P1-07" or summary["run_id"] != run_id
            or summary["reviews"] != len(rows) or len(sample) != len(rows)):
        raise ValueError("invalid or duplicate review IDs in the fixed P1-07 sample")
    return sample, summary, sha256(source_bytes).hexdigest()


def load_document_annotations(
    directory: Path, workbook: Path, *, run_id: str,
) -> tuple[list[LabeledReview], list[dict], dict]:
    sample, summary, sample_hash = read_review_sample(directory, run_id=run_id)
    workbook_bytes = workbook.read_bytes()
    labels = workbook_labels(workbook_bytes, sample)
    accepted = []
    exclusions = []
    exact = {}
    near = NearDuplicates()
    for review_id, row in sorted(sample.items()):
        ref = {"app_id": row["app_id"], "review_id": review_id}
        if review_id not in labels:
            exclusions.append({**ref, "reason": "missing_annotation"})
            continue
        checked, sentiment = labels[review_id]
        if checked != "yes":
            exclusions.append({**ref, "reason": "not_checked"})
            continue
        text = row["review_text_clean"]
        key = duplicate_text_key(text)
        if not key:
            exclusions.append({**ref, "reason": "empty_text"})
            continue
        if key in exact:
            exclusions.append({**ref, "reason": "duplicate_text", "related_review_id": exact[key]})
            continue
        match = near.add(review_id, key, word_shingles(key))
        if match is not None:
            exclusions.append({**ref, "reason": "near_duplicate_text", **match})
            continue
        exact[key] = review_id
        accepted.append(LabeledReview(row["app_id"], review_id, text, sentiment))

    provenance = {
        "annotation_workbook": str(workbook), "annotation_sha256": sha256(workbook_bytes).hexdigest(),
        "sample_reviews_sha256": sample_hash, "processed_reviews_sha256": summary["input_sha256"],
        "sample_reviews": len(sample), "confirmed_reviews": sum(checked == "yes" for checked, _ in labels.values()),
        "target": "document_sentiment", "confirmation": "checked=yes",
    }
    return accepted, exclusions, provenance
