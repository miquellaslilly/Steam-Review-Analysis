"""Import confirmed P2-01 informativeness and spam labels from the P1-07 sample."""

import logging
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from .artifacts import file_hash, json_bytes, publish_directory, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig, INFORMATIVENESS_CLASSES
from .document_annotations import read_review_sample, workbook_review_rows


LOGGER = logging.getLogger(__name__)
LABELS = {"informativeness": INFORMATIVENESS_CLASSES, "spam_or_irrelevant": ("yes", "no")}
COLUMNS = ("app_id", "review_id", "checked", *LABELS)


def import_informativeness_annotations(
    config: ExperimentConfig, *, run_id: str, workbook: Path, app_id: int | None = None,
) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    annotation_dir = config.data_dir / "annotations" / run_id
    sample, source, sample_hash = read_review_sample(annotation_dir, run_id=run_id)
    if app_id is not None and any(row["app_id"] != app_id for row in sample.values()):
        raise ValueError(f"the P1-07 sample includes reviews outside App ID {app_id}")
    content = workbook.read_bytes()
    entries = workbook_review_rows(content, sample, COLUMNS)

    labels = []
    exclusions = []
    for review_id, review in sorted(sample.items()):
        identity = {"app_id": review["app_id"], "review_id": review_id}
        entry = entries.get(review_id)
        if entry is None or entry["checked"] != "yes":
            reason = "missing_annotation" if entry is None else "not_checked"
            exclusions.append({**identity, "reason": reason})
            continue
        row = {**identity, "checked": "yes"}
        for field, choices in LABELS.items():
            value = str(entry[field] or "").strip().casefold()
            if value not in choices:
                raise ValueError(f"invalid confirmed {field} for review {review_id}: {value!r}")
            row[field] = value
        labels.append(row)

    now = datetime.now(UTC)
    destination = annotation_dir / "p2-01" / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-01", "run_id": run_id, "created_at": now.isoformat(),
        "status": "complete" if not exclusions else "awaiting_review",
        "source": {
            "workbook": str(workbook), "workbook_sha256": sha256(content).hexdigest(),
            "sample_reviews_sha256": sample_hash, "processed_reviews_sha256": source["input_sha256"],
            "seed": source["seed"],
        },
        "candidate_reviews": len(sample), "imported_reviews": len(labels),
        "exclusions": dict(Counter(row["reason"] for row in exclusions)),
        "label_counts": {field: dict(Counter(row[field] for row in labels)) for field in LABELS},
    }
    with publish_directory(destination) as pending:
        write_jsonl(pending / "review_labels.jsonl", labels)
        write_jsonl(pending / "exclusions.jsonl", exclusions)
        summary["review_labels_sha256"] = file_hash(pending / "review_labels.jsonl")
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-01 %s: %d of %d review labels imported in %s", run_id, len(labels), len(sample), destination)
    return destination, summary
