"""Import confirmed P1-07 sentence and aspect ratings without collapsing rows."""

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO

from openpyxl import load_workbook

from .document_annotations import DOCUMENT_LABELS, identifier


@dataclass(frozen=True)
class AspectLabel:
    aspect: str
    sentiment: str
    evidence: str
    start: int
    end: int


@dataclass(frozen=True)
class SegmentLabel:
    sentiment: str
    aspects: tuple[AspectLabel, ...]


def fragment_labels(content: bytes, sample: dict[str, dict]) -> dict[str, SegmentLabel]:
    required = ("app_id", "review_id", "segment_id", "checked", "sentiment", "has_aspect",
                "aspect", "aspect_sentiment", "evidence")
    labels = {}
    aspects = defaultdict(list)
    no_aspect = set()
    book = load_workbook(BytesIO(content), read_only=True, keep_links=False)
    try:
        if "Фрагменты" not in book.sheetnames:
            raise ValueError("annotation workbook must contain the sheet «Фрагменты»")
        rows = enumerate(book["Фрагменты"].values, start=1)
        for _, row in rows:
            if all(field in row for field in required):
                columns = {field: row.index(field) for field in required}
                break
        else:
            raise ValueError(f"missing Fragment sheet headers: {', '.join(required)}")

        for line, row in rows:
            entry = {field: row[index] for field, index in columns.items()}
            if str(entry["checked"] or "").strip().casefold() != "yes":
                continue
            segment_id = str(entry["segment_id"] or "").strip()
            segment = sample.get(segment_id)
            app_id = int(identifier(entry["app_id"], line, "app_id"))
            review_id = identifier(entry["review_id"], line, "review_id")
            if segment is None or (segment["app_id"], segment["review_id"]) != (app_id, review_id):
                raise ValueError(f"annotation outside the fixed P1-07 sample: {segment_id}")
            sentiment = str(entry["sentiment"] or "").strip().casefold()
            if sentiment not in DOCUMENT_LABELS or labels.get(segment_id, sentiment) != sentiment:
                raise ValueError(f"invalid or conflicting sentence sentiment for {segment_id}")
            labels[segment_id] = sentiment

            evidence = str(entry["evidence"] or "")
            start = segment["segment_text"].find(evidence) if evidence.strip() else -1
            if start == -1:
                raise ValueError(f"evidence is not a verbatim excerpt of {segment_id}, row {line}")
            has_aspect = str(entry["has_aspect"] or "").strip().casefold()
            aspect = str(entry["aspect"] or "").strip().casefold()
            aspect_sentiment = str(entry["aspect_sentiment"] or "").strip().casefold()
            if has_aspect == "no" and aspect in ("", "none") and not aspect_sentiment:
                no_aspect.add(segment_id)
                continue
            if has_aspect != "yes" or aspect in ("", "none") or aspect_sentiment not in DOCUMENT_LABELS:
                raise ValueError(f"invalid checked aspect for {segment_id}, row {line}")
            aspects[segment_id].append(AspectLabel(aspect, aspect_sentiment, evidence, start, start + len(evidence)))
    finally:
        book.close()

    if no_aspect.intersection(aspects):
        raise ValueError("a checked sentence is marked both with and without an aspect")
    return {key: SegmentLabel(sentiment, tuple(dict.fromkeys(aspects[key]))) for key, sentiment in labels.items()}
