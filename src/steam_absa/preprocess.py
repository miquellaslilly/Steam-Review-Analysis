"""Preserve original reviews and prepare a minimally cleaned model input."""

import html
import json
import logging
import re
import unicodedata
from hashlib import sha256
from pathlib import Path

from .artifacts import json_bytes, read_jsonl, write_bytes, write_jsonl
from .collect import locked, validate_id
from .config import ExperimentConfig


LOGGER = logging.getLogger(__name__)
HTML_INLINE_TAGS = frozenset(
    "a abbr b bdi bdo cite code del em font i ins kbd mark q s samp small span strike strong sub sup time tt u var".split()
)
HTML_BLOCK_TAGS = frozenset(
    "article aside blockquote br caption dd details div dl dt footer h1 h2 h3 h4 h5 h6 header hr "
    "li main nav ol p pre section summary table tbody td tfoot th thead tr ul".split()
)
HTML_VOID_TAGS = frozenset("area col embed img input link meta source track wbr".split())
# Quoted attribute values may contain angle brackets.
HTML_ATTRIBUTES = r"""(?:[^<>'"]|"[^"]*"|'[^']*')*"""
HTML_MARKUP = re.compile(
    rf"<!--.*?-->|<!(?:doctype)\s+[^<>]*>"
    rf"|<(?P<hidden>script|style)(?=[\s>]){HTML_ATTRIBUTES}>.*?</(?P=hidden)\s*>"
    rf"|</?(?P<tag>[a-z][a-z0-9]*)(?=[\s/>]){HTML_ATTRIBUTES}>",
    re.IGNORECASE | re.DOTALL,
)
HTML_ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
STEAM_BLOCK_TAGS = frozenset("h1 h2 h3 hr list olist * quote code table tr th td".split())
STEAM_MARKUP = re.compile(
    r"\[noparse\](?P<literal>.*?)\[/noparse\]"
    r"|\[/?(?P<tag>b|i|u|strike|spoiler|url|noparse|h[123]|hr|list|olist|\*|quote|code|table|tr|th|td)"
    r"(?:=[^\]\r\n]*)?\]",
    re.IGNORECASE | re.DOTALL,
)


def replace_html_tag(match: re.Match[str]) -> str:
    name = (match["tag"] or "").lower()
    if name in HTML_BLOCK_TAGS or match["hidden"]:
        return " "
    if not name or name in HTML_INLINE_TAGS or name in HTML_VOID_TAGS:
        return ""
    return match[0]


def replace_steam_tag(match: re.Match[str]) -> str:
    if match["literal"] is not None:
        return match["literal"]
    return " " if match["tag"].lower() in STEAM_BLOCK_TAGS else ""


def character_for_model(character: str) -> str:
    if character.isspace():
        return " "
    if (unicodedata.category(character) not in ("Cc", "Cf")
            or character in ("\u200c", "\u200d")
            or "\U000e0020" <= character <= "\U000e007f"):
        return character
    return ""


def remove_controls(text: str) -> str:
    return "".join(map(character_for_model, text))


MARKUP_REPLACEMENTS = (
    (HTML_MARKUP, replace_html_tag),
    (STEAM_MARKUP, replace_steam_tag),
    (HTML_ENTITY, lambda match: html.unescape(match[0])),
)


def clean_review_text(text: str) -> str:
    """Remove presentation markup and invisible controls while retaining visible wording."""
    for pattern, replace in MARKUP_REPLACEMENTS:
        text = pattern.sub(replace, text)
    clean = " ".join(remove_controls(text).split())
    return clean if any(character.isprintable() and not character.isspace() for character in clean) else ""


def clean_review_with_offsets(original: str) -> tuple[str, list[tuple[int, int]]]:
    """Return the P1-05 text and the original half-open span of each character."""
    text = original
    offsets = [(index, index + 1) for index in range(len(original))]
    for pattern, replace in MARKUP_REPLACEMENTS:
        parts = []
        mapped = []
        previous = 0
        for match in pattern.finditer(text):
            start, end = match.span()
            word = replace(match)
            parts.extend((text[previous:start], word))
            mapped.extend(offsets[previous:start])
            if word == match[0]:
                mapped.extend(offsets[start:end])
            elif pattern is STEAM_MARKUP and match["literal"] is not None:
                left, right = match.span("literal")
                mapped.extend(offsets[left:right])
            elif word:
                mapped.extend([(offsets[start][0], offsets[end - 1][1])] * len(word))
            previous = end
        parts.append(text[previous:])
        mapped.extend(offsets[previous:])
        text, offsets = "".join(parts), mapped

    cleaned = []
    mapped = []
    space = None
    for character, (start, end) in zip(text, offsets, strict=True):
        character = character_for_model(character)
        if character == " ":
            if cleaned:
                space = (space[0] if space else start, end)
        elif character:
            if space:
                cleaned.append(" ")
                mapped.append(space)
                space = None
            cleaned.append(character)
            mapped.append((start, end))
    return ("".join(cleaned), mapped) if any(ch.isprintable() and not ch.isspace() for ch in cleaned) else ("", [])


def preprocess_corpus(config: ExperimentConfig, *, run_id: str, app_id: int | None = None) -> dict:
    run_id = validate_id(run_id)
    source = config.data_dir / "audited" / run_id / "reviews.jsonl"
    audit_summary = config.results_dir / "audit" / run_id / "summary.json"
    provenance = json.loads(audit_summary.read_bytes())
    original_bytes = source.read_bytes()
    source_hash = sha256(original_bytes).hexdigest()
    if source_hash != provenance["audited_reviews_sha256"]:
        raise ValueError(f"audited corpus checksum mismatch: {source}")

    rows = read_jsonl(source, content=original_bytes)
    if len(rows) != provenance["eligible"]["reviews"]:
        raise ValueError(f"audited corpus count differs from summary: {source}")
    if app_id is not None and any(row.get("app_id") != app_id for row in rows):
        raise ValueError(f"{run_id} contains reviews outside App ID {app_id}")

    processed = []
    warnings = []
    changed = 0
    for line_number, row in enumerate(rows, 1):
        original = row.get("review_text")
        if not isinstance(original, str):
            raise ValueError(f"{source}:{line_number}: expected a string in review_text")
        cleaned = clean_review_text(original)
        processed.append({**row, "review_text_clean": cleaned})
        changed += original != cleaned
        if not cleaned:
            warnings.append({
                "app_id": row["app_id"], "review_id": row["review_id"],
                "raw_page": row["raw_page"], "raw_index": row["raw_index"],
                "issue": "empty_after_cleaning",
            })

    output_dir = config.data_dir / "processed" / run_id
    report_dir = config.results_dir / "preprocess" / run_id
    output = output_dir / "reviews.jsonl"
    processed_bytes = b"".join(json_bytes(row) for row in processed)
    summary = {
        "stage": "P1-05",
        "run_id": run_id,
        "input_sha256": source_hash,
        "processed_sha256": sha256(processed_bytes).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "reviews": len(processed),
        "changed": changed,
        "unchanged": len(processed) - changed,
        "empty_after_cleaning": len(warnings),
    }
    with locked(output_dir):
        write_bytes(output, processed_bytes)
        write_jsonl(report_dir / "warnings.jsonl", warnings)
        write_bytes(report_dir / "summary.json", json_bytes(summary))
    LOGGER.info(
        "Preprocess %s: %d reviews, %d changed, %d empty after cleaning; output in %s",
        run_id, len(processed), changed, len(warnings), output,
    )
    return summary
