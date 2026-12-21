"""Split cleaned Steam reviews into ordered, source-addressable sentences."""

import json
import logging
import re
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from .artifacts import json_bytes, read_jsonl, write_bytes, write_jsonl
from .collect import locked, validate_id
from .config import ExperimentConfig


LOGGER = logging.getLogger(__name__)
TERMINATORS = ".!?…。！？｡؟"
CLOSERS = "\"'”’»)]}」』）】》"
OPENERS = "\"'“‘«([{「『（【《"
SENTENCE_END = re.compile(
    rf"(?P<marks>[{re.escape(TERMINATORS)}]+)(?P<closers>[{re.escape(CLOSERS)}]*)"
)
URL = re.compile(r"""(?i)(?:\bhttps?://|\bwww\.)[^\s<>"“”«»]+""")
WORD_WITH_PERIOD = re.compile(r"\b([A-Za-z]+(?:\.[A-Za-z]+)*)\.$")
ABBREVIATIONS = frozenset("mr mrs ms dr prof st vs e.g i.e cf viz".split())
NUMBER_PREFIXES = frozenset("no fig ch vol ver v".split())


def is_abbreviation(token: str, next_character: str) -> bool:
    folded = token.casefold()
    if folded in ABBREVIATIONS:
        return True
    if folded in NUMBER_PREFIXES:
        return next_character.isdecimal()
    if len(token) == 1:
        return token.isupper() and token != "I" and next_character.isupper()
    if folded in ("etc", "a.m", "p.m") or all(len(part) == 1 for part in token.split(".")):
        return next_character.islower()
    return False


def is_sentence_end(text: str, match: re.Match[str], following: int, start: int) -> bool:
    if following == len(text):
        return True

    next_letter = following
    while next_letter < len(text) and text[next_letter] in OPENERS:
        next_letter += 1
    next_character = text[next_letter:next_letter + 1]
    marks = match["marks"]
    if marks == ".":
        if following == match.end():
            return False  # Includes decimals, versions, domains, and dots inside abbreviations.
        prefix = text[max(start, match.start() - 24):match.end("marks")]
        token = WORD_WITH_PERIOD.search(prefix)
        return token is None or not is_abbreviation(token[1], next_character)
    if all(mark in ".…" for mark in marks):
        return not next_character.islower()
    if match["closers"] and next_character.islower():
        return False  # Keep a quoted interjection or parenthesis with its continuation.
    return True


def sentence_spans(text: str) -> Iterator[tuple[int, int]]:
    """Yield half-open character offsets into the exact input string."""
    links = iter(
        (match.start(), match.start() + len(match[0].rstrip(TERMINATORS + CLOSERS)))
        for match in URL.finditer(text)
    )
    link = next(links, None)
    start = 0
    while start < len(text) and text[start].isspace():
        start += 1
    for match in SENTENCE_END.finditer(text, start):
        while link is not None and link[1] <= match.start():
            link = next(links, None)
        if link is not None and link[0] <= match.start() < link[1]:
            continue

        following = match.end()
        while following < len(text) and text[following].isspace():
            following += 1
        if is_sentence_end(text, match, following, start):
            yield start, match.end()
            start = following

    end = len(text.rstrip())
    if start < end:
        yield start, end


def segment_corpus(config: ExperimentConfig, *, run_id: str, app_id: int | None = None) -> dict:
    run_id = validate_id(run_id)
    directory = config.data_dir / "processed" / run_id
    source = directory / "reviews.jsonl"
    preprocess_summary = config.results_dir / "preprocess" / run_id / "summary.json"
    provenance = json.loads(preprocess_summary.read_bytes())
    original_bytes = source.read_bytes()
    source_hash = sha256(original_bytes).hexdigest()
    if source_hash != provenance["processed_sha256"]:
        raise ValueError(f"processed corpus checksum mismatch: {source}")

    rows = read_jsonl(source, content=original_bytes)
    if len(rows) != provenance["reviews"]:
        raise ValueError(f"processed corpus count differs from summary: {source}")
    if app_id is not None and any(row.get("app_id") != app_id for row in rows):
        raise ValueError(f"{run_id} contains reviews outside App ID {app_id}")

    reviews = set()
    segments = []
    warnings = []
    for line_number, row in enumerate(rows, 1):
        text = row.get("review_text_clean")
        review_key = row.get("app_id"), row.get("review_id")
        game, review = review_key
        if not isinstance(text, str):
            raise ValueError(f"{source}:{line_number}: expected a string in review_text_clean")
        if (
            type(game) is not int or game < 1
            or not isinstance(review, str) or not re.fullmatch(r"[1-9][0-9]*", review)
        ):
            raise ValueError(f"{source}:{line_number}: invalid review identifier")
        if review_key in reviews:
            raise ValueError(f"{source}:{line_number}: duplicate review {game}:{review}")
        reviews.add(review_key)
        reference = {key: row[key] for key in ("app_id", "review_id", "raw_page", "raw_index")}

        spans = list(sentence_spans(text))
        if not spans:
            warnings.append({**reference, "issue": "empty_cleaned_text"})
        for number, (start, end) in enumerate(spans, 1):
            segments.append({
                **reference,
                "segment_id": f"{game}:{review}:{number}",
                "segment_number": number,
                "segment_text": text[start:end],
                "start_char": start,
                "end_char": end,
            })

    output = directory / "segments.jsonl"
    report_dir = config.results_dir / "segment" / run_id
    segment_bytes = b"".join(json_bytes(row) for row in segments)
    summary = {
        "stage": "P1-06",
        "run_id": run_id,
        "input_sha256": source_hash,
        "segments_sha256": sha256(segment_bytes).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "reviews": len(rows),
        "reviews_with_segments": len(rows) - len(warnings),
        "empty_reviews": len(warnings),
        "segments": len(segments),
    }
    with locked(directory):
        write_bytes(output, segment_bytes)
        write_jsonl(report_dir / "warnings.jsonl", warnings)
        write_bytes(report_dir / "summary.json", json_bytes(summary))
    LOGGER.info(
        "Segment %s: %d sentences from %d reviews; %d empty reviews logged; output in %s",
        run_id, len(segments), summary["reviews_with_segments"], len(warnings), output,
    )
    return summary
