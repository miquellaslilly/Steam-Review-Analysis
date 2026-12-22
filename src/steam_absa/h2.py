"""Compare Steam recommendations with the aspect assessments from P1-15."""

import csv
import json
import logging
import platform
import re
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .h2_report import save_report
from .h2_review import CHECK_FIELDS, REFERENCE_FIELDS, review_sample, spreadsheet_text
from .reason_rules import aspect_cues


LOGGER = logging.getLogger(__name__)
NONNEGATIVE_DOCUMENT = {"positive", "neutral"}
SITUATIONS = ("S1", "S2", "S3", "S4", "other")
MIN_GROUP = 30
EXCERPT_CUES = {
    "negative": re.compile(r"\b(?:bad|broken|bug\w*|crash\w*|frustrat\w*|horrible|terrible|awful|clunky|janky|"
                           r"unresponsive|unplayable|stutter\w*|lag\w*|boring|annoy\w*|awkward|issue\w*|problem\w*|"
                           r"too (?:hard|short|long|expensive)|no option)\b", re.I),
    "positive": re.compile(r"\b(?:great|excellent|love\w*|fun|beautiful|nice|enjoy\w*|smooth|amazing|satisf\w*)\b", re.I),
}
QUALIFIED_PRAISE = re.compile(r"\b(?:not|never|but|however|instead|hardly|barely|than)\b", re.I)


def rate(count: int, total: int) -> float | None:
    return count / total if total else None


def difference(a: float | None, b: float | None) -> float | None:
    return 100 * (a - b) if a is not None and b is not None else None


def situations(vote: bool, sentiment: str | None, positive: int, negative: int) -> list[str]:
    matches = {
        "S1": not vote and 0 < negative and negative >= positive,
        "S2": not vote and (positive > negative or (sentiment in NONNEGATIVE_DOCUMENT and negative == 1)),
        "S3": vote and positive > negative,
        "S4": vote and negative > 0,
    }
    return [name for name, matched in matches.items() if matched]


def checked_quote(row: dict, original: str, *, field: str = "evidence") -> None:
    start, end = row[f"{field}_start_char"], row[f"{field}_end_char"]
    if not 0 <= start < end <= len(original) or original[start:end] != row[field]:
        raise ValueError(f"{field} in {row['segment_id']} differs from the original review")


def classify_review(row: dict, original: str) -> dict:
    ratings = row["aspects"]
    labels = {"positive", "negative", "neutral"}
    for rating in ratings:
        if not rating["aspect"] or rating["aspect_sentiment"] not in labels:
            raise ValueError(f"invalid aspect rating in {rating['segment_id']}")
        checked_quote(rating, original)
    for reason in [*row["recommendation_reasons"], *(reason for rating in ratings for reason in rating["reasons"])]:
        checked_quote(reason, original)
        checked_quote(reason, original, field="reason")
        if not reason["evidence_start_char"] <= reason["reason_start_char"] < reason["reason_end_char"] <= reason["evidence_end_char"]:
            raise ValueError(f"reason falls outside its evidence in {reason['segment_id']}")
    named = {rating["aspect"] for rating in ratings}
    negative = {rating["aspect"] for rating in ratings if rating["aspect_sentiment"] == "negative"}
    positive = {rating["aspect"] for rating in ratings if rating["aspect_sentiment"] == "positive"} - negative
    vote, sentiment = row["recommended"], row["document_sentiment"]
    if sentiment not in labels | {None}:
        raise ValueError(f"invalid document sentiment for {review_key(row)}")
    memberships = situations(vote, sentiment, len(positive), len(negative)) if vote is not None else []
    primary = memberships[-1] if memberships else "other"
    divergence = None
    if vote is False and sentiment in NONNEGATIVE_DOCUMENT:
        divergence = "nonnegative_text_negative_vote"
    if vote is True and sentiment == "negative":
        divergence = "negative_text_positive_vote"
    source_quote = original[:280]
    return {
        **row, "aspects_mentioned": sorted(named), "negative_aspects": sorted(negative),
        "positive_aspects": sorted(positive), "neutral_only_aspects": sorted(named - negative - positive),
        "situation": primary, "matching_situations": memberships, "divergence": divergence,
        "sole_negative_aspect": next(iter(negative)) if len(negative) == 1 else None,
        "sole_negative_with_other_aspects": len(negative) == 1 and len(named) > 1,
        "source_excerpt": {"evidence": source_quote, "evidence_start_char": 0, "evidence_end_char": len(source_quote)},
    }


def association_tables(rows: list[dict]) -> list[dict]:
    negative_votes = sum(row["recommended"] is False for row in rows)
    positive_votes = len(rows) - negative_votes
    baseline = [row for row in rows if not row["negative_aspects"]]
    baseline_refusals = sum(not row["recommended"] for row in baseline)
    p_baseline = rate(baseline_refusals, len(baseline))
    aspects = sorted({aspect for row in rows for aspect in row["aspects_mentioned"]})
    table = []
    for aspect in aspects:
        negative = [row for row in rows if aspect in row["negative_aspects"]]
        refusals = sum(not row["recommended"] for row in negative)
        other_total = len(rows) - len(negative)
        p_negative = rate(refusals, len(negative))
        p_other = rate(negative_votes - refusals, other_total)
        sole = [row for row in negative if row["sole_negative_aspect"] == aspect]
        with_others = [row for row in sole if row["sole_negative_with_other_aspects"]]
        sole_refusals = sum(not row["recommended"] for row in sole)
        with_others_refusals = sum(not row["recommended"] for row in with_others)
        strict_rate = rate(with_others_refusals, len(with_others))
        table.append({
            "aspect": aspect, "negative_votes_total": negative_votes, "positive_votes_total": positive_votes,
            "aspect_negative_with_negative_vote": refusals,
            "aspect_negative_with_positive_vote": len(negative) - refusals,
            "p_aspect_negative_given_negative_vote": rate(refusals, negative_votes),
            "p_aspect_negative_given_positive_vote": rate(len(negative) - refusals, positive_votes),
            "aspect_negative_total": len(negative), "p_negative_vote_given_aspect_negative": p_negative,
            "aspect_not_negative_total": other_total, "aspect_not_negative_with_negative_vote": negative_votes - refusals,
            "p_negative_vote_given_aspect_not_negative": p_other,
            "difference_pp": difference(p_negative, p_other),
            "small_group": min(len(negative), other_total, negative_votes, positive_votes) < MIN_GROUP,
            "sole_negative_total": len(sole), "sole_negative_with_negative_vote": sole_refusals,
            "p_negative_vote_given_sole_negative": rate(sole_refusals, len(sole)),
            "sole_with_others_total": len(with_others), "sole_with_others_negative_votes": with_others_refusals,
            "p_negative_vote_given_sole_with_others": strict_rate,
            "no_negative_aspects_total": len(baseline), "no_negative_aspects_negative_votes": baseline_refusals,
            "p_negative_vote_given_no_negative_aspects": p_baseline,
            "sole_difference_pp": difference(strict_rate, p_baseline),
            "sole_small_group": min(len(with_others), len(baseline)) < MIN_GROUP,
            "nonnegative_text_negative_vote_with_aspect_negative": sum(
                row["divergence"] == "nonnegative_text_negative_vote" for row in negative
            ),
        })
    return table


def excerpt_order(rating: dict) -> tuple:
    text = rating["evidence"]
    polarity_cue = EXCERPT_CUES.get(rating["aspect_sentiment"])
    return (rating["aspect"] not in aspect_cues(text), polarity_cue is not None and not polarity_cue.search(text),
            len(text) > 225, not bool(rating["reasons"]), abs(len(text) - 105), rating["segment_id"])


def best_rating(row: dict, aspect: str | None = None, sentiment: str | None = None) -> dict | None:
    candidates = [rating for rating in row["aspects"] if aspect in (None, rating["aspect"])
                  and sentiment in (None, rating["aspect_sentiment"])]
    return min(candidates, key=lambda rating: (rating["aspect_sentiment"] != "negative", excerpt_order(rating)),
               default=None)


def evidence_case(row: dict, rating: dict | None) -> dict:
    aspect_and_quote = ({field: rating[field] for field in (
        "aspect", "aspect_sentiment", "evidence", "evidence_start_char", "evidence_end_char", "segment_id", "reasons",
    )} if rating else {**row["source_excerpt"], "aspect": None, "segment_id": None, "reasons": []})
    return {**{field: row[field] for field in ("app_id", "review_id", "recommended", "document_sentiment")},
            **aspect_and_quote}


def representative(rows: list[dict], *, aspect: str | None = None, sentiment: str | None = None,
                   with_positive: bool = False) -> dict | None:
    candidates = [(row, rating) for row in rows
                  if (rating := best_rating(row, aspect, sentiment))]
    if not candidates:
        return evidence_case(rows[0], None) if rows and aspect is None else None
    praise = {}
    if with_positive:
        for row, _ in candidates:
            positive = [rating for rating in row["aspects"] if rating["aspect_sentiment"] == "positive"
                        and EXCERPT_CUES["positive"].search(rating["evidence"])
                        and not QUALIFIED_PRAISE.search(rating["evidence"])]
            if positive:
                praise[review_key(row)] = min(positive, key=excerpt_order)
    row, rating = min(candidates, key=lambda pair: (with_positive and review_key(pair[0]) not in praise,
                                                  excerpt_order(pair[1]), review_key(pair[0])))
    case = evidence_case(row, rating)
    if review_key(row) in praise:
        case["positive_example"] = evidence_case(row, praise[review_key(row)])
    return case


def save_csv(path: Path, rows: list[dict], fields: tuple[str, ...] = ()) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if fields or rows:
            writer = csv.DictWriter(stream, fieldnames=fields or tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare_recommendations(config: ExperimentConfig, *, run_id: str, reason_run: str,
                            app_id: int | None = None) -> tuple[Path, dict]:
    run_id, reason_run = map(validate_id, (run_id, reason_run))
    parent = config.results_dir / "reasons" / run_id / reason_run
    manifest = json.loads((parent / "summary.json").read_bytes())
    if manifest["stage"] != "P1-15" or manifest["run_id"] != run_id or manifest["app_id"] != app_id:
        raise ValueError("P1-15 artifact must match the corpus and App ID scope")
    source = manifest["source"]
    reviews = read_checked(parent / "reviews.jsonl", manifest["reviews_output_sha256"])
    processed = config.data_dir / "processed" / run_id / "reviews.jsonl"
    originals = {review_key(row): row for row in read_checked(processed, source["reviews_sha256"])
                 if app_id in (None, row["app_id"])}
    if (len(reviews) != len(originals) or {review_key(row) for row in reviews} != originals.keys()
            or len(reviews) != manifest["counts"]["reviews"]):
        raise ValueError("P1-15 reviews do not cover the selected P1-05 corpus")
    rows = []
    for row in reviews:
        original = originals[review_key(row)]
        vote = row["recommended"]
        if vote is not original["recommended"] or (vote is not None and type(vote) is not bool):
            raise ValueError(f"invalid Steam recommendation for {review_key(row)}")
        rows.append(classify_review(row, original["review_text"]))
    known = [row for row in rows if row["recommended"] is not None]
    unknown = [{"app_id": row["app_id"], "review_id": row["review_id"], "reason": "missing_steam_recommendation"}
               for row in rows if row["recommended"] is None]
    if not known:
        raise ValueError("the corpus contains no known Steam recommendations")
    by_primary = Counter(row["situation"] for row in known)
    by_membership = Counter(code for row in known for code in (row["matching_situations"] or ["other"]))
    situations_table = [
        {"situation": code, "exclusive_reviews": by_primary[code], "share_of_known": rate(by_primary[code], len(known)),
         "matching_reviews": by_membership[code], "matching_share_of_known": rate(by_membership[code], len(known))}
        for code in SITUATIONS
    ]
    association = association_tables(known)
    divergent = [row for row in known if row["divergence"]]
    focus = [row for row in divergent if row["situation"] == "S2" and row["negative_aspects"]]
    sole = [row for row in known if row["sole_negative_with_other_aspects"]]
    negative_vote = [row for row in known if row["recommended"] is False]
    positive_vote = [row for row in known if row["recommended"] is True]
    reason_aspects = Counter(aspect for row in negative_vote for aspect in {
        rating["aspect"] for rating in row["aspects"] if rating["aspect_sentiment"] == "negative" and rating["reasons"]
    })
    quote_examples = [
        {"aspect": metric["aspect"], "negative_vote": representative(negative_vote, aspect=metric["aspect"], sentiment="negative"),
         "positive_vote": representative(positive_vote, aspect=metric["aspect"], sentiment="negative"),
         "sole_negative_vote": representative([row for row in sole if row["recommended"] is False
                                                and row["sole_negative_aspect"] == metric["aspect"]],
                                               aspect=metric["aspect"], sentiment="negative")}
        for metric in association
    ]
    # The manual audit is sampled outside the upstream fitting and tuning sets.
    p1_12 = config.results_dir / "predictions" / run_id / validate_id(source["p1_12_run"])
    prediction = json.loads((p1_12 / "summary.json").read_bytes())
    if (prediction["stage"] != "P1-12" or prediction["run_id"] != run_id
            or prediction["artifacts_sha256"]["reviews.jsonl"] != source["review_predictions_sha256"]):
        raise ValueError("P1-12 manifest does not match the P1-15 run")
    p1_11_run = validate_id(prediction["source"]["p1_11_run"])
    p1_11_splits = config.results_dir / "sentiment" / run_id / p1_11_run / "splits.jsonl"
    fitted = {review_key(row) for row in read_checked(p1_11_splits, prediction["source"]["p1_11_splits_sha256"])
              if row["split"] in ("train", "validation")}
    audit = review_sample(known, originals, fitted, config.seed, best_rating)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-04" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    summary = {
        "stage": "P2-04", "run_id": run_id, "app_id": app_id, "created_at": now.isoformat(), "seed": config.seed,
        "source": {"p1_15_run": reason_run, "p1_15_reviews_sha256": manifest["reviews_output_sha256"],
                   "p1_12_run": source["p1_12_run"], "p1_11_run": p1_11_run,
                   "p1_11_splits_sha256": prediction["source"]["p1_11_splits_sha256"],
                   "processed_reviews_sha256": source["reviews_sha256"],
                   "p1_12_models": {key: value for key, value in prediction["artifacts_sha256"].items()
                                    if key.endswith(".joblib")}},
        "versions": {"python": platform.python_version(), "steam-absa": version("steam-absa"),
                     "matplotlib": version("matplotlib")},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("h2.py", "h2_report.py", "h2_review.py")},
        "settings": {"min_group_size": MIN_GROUP, "corpus_filter": "none", "exclusive_priority": ["S2", "S4"]},
        "known_recommendation": len(known), "unknown_recommendation": len(unknown),
        "negative_recommendations": len(negative_vote), "positive_recommendations": len(positive_vote),
        "unscored_documents": sum(row["document_sentiment"] is None for row in known),
        "situations": situations_table, "associations": association, "main_case": len(focus),
        "divergences": dict(Counter(row["divergence"] for row in divergent)),
        "divergence_without_negative_aspect": sum(row["recommended"] is False and not row["negative_aspects"]
                                                 for row in divergent),
        "negative_aspects_with_reasons": dict(reason_aspects),
        "human_review": {"status": "pending", "checked": 0, "sample": dict(Counter(row["group"] for row in audit))},
    }
    with publish_directory(directory) as pending:
        save_csv(pending / "situations.csv", situations_table)
        save_csv(pending / "associations.csv", association, ("aspect",) if not association else ())
        write_jsonl(pending / "review_situations.jsonl", known)
        write_jsonl(pending / "disagreements.jsonl", (
            {**row, "example": evidence_case(row, best_rating(row))} for row in divergent
        ))
        write_jsonl(pending / "association_quotes.jsonl", quote_examples)
        write_jsonl(pending / "exclusions.jsonl", unknown)
        write_jsonl(pending / "review_sample.jsonl", audit)
        safe_audit = [{key: spreadsheet_text(value) if isinstance(value, str) else value for key, value in row.items()}
                      for row in audit]
        save_csv(pending / "review_sample.csv", safe_audit, () if audit else REFERENCE_FIELDS + CHECK_FIELDS)
        tones = {"S1": "negative", "S3": "positive", "S4": "negative"}
        examples = {code: representative([row for row in known if row["situation"] == code], sentiment=tones.get(code))
                    for code in SITUATIONS if code != "other"}
        save_report(pending, summary, quote_examples, examples,
                    representative(focus, sentiment="negative", with_positive=True),
                    representative([row for row in divergent if row["recommended"] is True], sentiment="negative"))
        summary["artifacts_sha256"] = {path.name: file_hash(path) for path in sorted(pending.iterdir())}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-04 %s: %d reviews analyzed, %d model disagreements, saved in %s",
                run_id, len(known), len(divergent), directory)
    return directory, summary
