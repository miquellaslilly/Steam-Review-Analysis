"""Aggregate report tables and retain the evidence behind the counts."""

from collections import Counter, defaultdict
from pathlib import Path

from .annotations import review_key
from .artifacts import write_jsonl
from .audit import duplicate_text_key
from .h2 import MIN_GROUP, NONNEGATIVE_DOCUMENT, checked_quote, difference, excerpt_order, rate, save_csv
from .h2_review import spreadsheet_text


TONES = ("negative", "neutral", "positive")
VOTES = {"recommended": True, "not_recommended": False, "unknown": None}


def distributions(reviews: list[dict]) -> dict:
    recommendation = Counter(row["recommended"] for row in reviews)
    informativeness = Counter(row["informativeness"] for row in reviews)
    aspects, ratings, opinion = Counter(), Counter(), Counter()
    for row in reviews:
        pairs = {(item["aspect"], item["aspect_sentiment"]) for item in row["aspects"]}
        aspects.update({aspect for aspect, _ in pairs})
        ratings.update((item["aspect"], item["aspect_sentiment"]) for item in row["aspects"])
        opinion.update((aspect, tone, row["recommended"]) for aspect, tone in pairs)
    return {
        "recommendations": [{"recommendation": name, "reviews": recommendation[vote],
                             "share": rate(recommendation[vote], len(reviews))}
                            for name, vote in VOTES.items()],
        "informativeness": [{"class": name, "reviews": n, "share": rate(n, len(reviews))}
                            for name, n in sorted(informativeness.items())],
        "aspects": [{"aspect": name, "reviews": n,
                     **{f"reviews_{tone}": sum(opinion[name, tone, vote] for vote in VOTES.values()) for tone in TONES},
                     **{f"ratings_{tone}": ratings[name, tone] for tone in TONES}}
                    for name, n in aspects.most_common()],
        "aspect_recommendation": [
            {"aspect": name, "aspect_sentiment": tone, "recommendation": label,
             "reviews": opinion[name, tone, vote], "recommendation_total": recommendation[vote],
             "share_of_recommendation": rate(opinion[name, tone, vote], recommendation[vote])}
            for name in sorted(aspects) for tone in TONES for label, vote in VOTES.items()
        ],
    }


def strict_group(row: dict) -> str | None:
    """Keep only reviews with >=2 detected aspects and no negative fragment elsewhere."""
    if row["document_sentiment"] not in NONNEGATIVE_DOCUMENT or row["recommended"] is None:
        return None
    names = {item["aspect"] for item in row["aspects"]}
    negatives = [item for item in row["aspects"] if item["aspect_sentiment"] == "negative"]
    negative_names = {item["aspect"] for item in negatives}
    focal_segments = {item["segment_id"] for item in negatives}
    if len(names) < 2 or len(negative_names) > 1 or any(
        item["segment_sentiment"] == "negative" and item["segment_id"] not in focal_segments
        for item in row["segments"]
    ):
        return None
    return next(iter(negative_names), "baseline")


def applied_associations(reviews: list[dict], error_keys: set) -> tuple[list[dict], list[dict], dict, dict]:
    groups, examples = defaultdict(list), {}
    for row in reviews:
        group = strict_group(row)
        if group is not None:
            groups[group].append(row)
    baseline = groups.pop("baseline", [])
    baseline_votes = sum(row["recommended"] is False for row in baseline)
    background = rate(baseline_votes, len(baseline))
    metrics, members = [], []
    for aspect, members_of_aspect in sorted(groups.items()):
        refusals = sum(row["recommended"] is False for row in members_of_aspect)
        probability = rate(refusals, len(members_of_aspect))
        metrics.append({
            "aspect": aspect, "reviews": len(members_of_aspect), "not_recommended": refusals,
            "rate": probability, "baseline_total": len(baseline), "baseline_not_recommended": baseline_votes,
            "baseline_rate": background, "difference_pp": difference(probability, background),
            "small_group": min(len(members_of_aspect), len(baseline)) < MIN_GROUP,
        })
        candidates = [
            (row, item) for row in members_of_aspect
            if row["recommended"] is False and review_key(row) not in error_keys
            for item in row["aspects"] if item["aspect_sentiment"] == "negative"
        ]
        if candidates:
            row, rating = min(candidates, key=lambda pair: (excerpt_order(pair[1]), review_key(pair[0])))
            checked_quote(rating, row["review_text"])
            examples[aspect] = {"app_id": row["app_id"], "review_id": row["review_id"],
                                "segment_id": rating["segment_id"], "evidence": rating["evidence"],
                                "evidence_start_char": rating["evidence_start_char"],
                                "evidence_end_char": rating["evidence_end_char"]}
    for name, rows in [("baseline", baseline), *sorted(groups.items())]:
        for row in rows:
            members.append({
                "group": name, "app_id": row["app_id"], "review_id": row["review_id"],
                "recommended": row["recommended"], "document_sentiment": row["document_sentiment"],
                "negative_segment_ids": "|".join(sorted({item["segment_id"] for item in row["aspects"]
                                                         if item["aspect_sentiment"] == "negative"})),
            })
    return metrics, members, examples, {"reviews": len(baseline), "not_recommended": baseline_votes, "rate": background}


def reason_tables(reviews: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    examples, by_phrase, by_aspect = [], defaultdict(set), defaultdict(set)
    representative = {}
    for row in reviews:
        key = review_key(row)
        for item in row["aspects"]:
            tone, aspect = item["aspect_sentiment"], item["aspect"]
            if tone not in ("positive", "negative"):
                continue
            for reason in item["reasons"]:
                checked_quote(reason, row["review_text"])
                checked_quote(reason, row["review_text"], field="reason")
                phrase = duplicate_text_key(reason["reason"])
                by_phrase[tone, phrase].add(key)
                by_aspect[tone, aspect].add(key)
                ref = {"app_id": row["app_id"], "review_id": row["review_id"], "aspect": aspect,
                       "aspect_sentiment": tone, **reason}
                examples.append(ref)
                representative.setdefault((tone, phrase), ref)
    topics = [{"sentiment": tone, "aspect": aspect, "reviews": len(keys)}
              for (tone, aspect), keys in sorted(by_aspect.items(), key=lambda p: (p[0][0], -len(p[1]), p[0][1]))]
    phrases = []
    for (tone, phrase), keys in sorted(by_phrase.items(), key=lambda p: (p[0][0], -len(p[1]), p[0][1])):
        sample = representative[tone, phrase]
        phrases.append({"sentiment": tone, "reason": sample["reason"], "reviews": len(keys),
                        "app_id": sample["app_id"], "review_id": sample["review_id"], "segment_id": sample["segment_id"]})
    return topics, phrases, examples


def publish_tables(directory: Path, reviews: list[dict], audit_errors: list[dict],
                   game_id: int) -> dict:
    tables = directory / "tables"
    data = distributions(reviews)
    game_rows = [row for row in reviews if row["app_id"] == game_id]
    game = distributions(game_rows)
    for name, rows in data.items():
        save_csv(tables / f"{name}.csv", rows)
        save_csv(tables / f"game_{name}.csv", game[name])

    metrics, members, examples, baseline = applied_associations(reviews, {review_key(row) for row in audit_errors})
    save_csv(tables / "strict_associations.csv", metrics, () if metrics else ("aspect",))
    save_csv(tables / "strict_members.csv", members, () if members else ("group", "app_id", "review_id"))
    write_jsonl(tables / "strict_examples.jsonl", ({"aspect": name, **row} for name, row in sorted(examples.items())))
    topics, phrases, reasons = reason_tables(reviews)
    safe_phrases = [{**row, "reason": spreadsheet_text(row["reason"])} for row in phrases]
    save_csv(tables / "reason_phrases.csv", safe_phrases, () if phrases else ("sentiment", "reason"))
    save_csv(tables / "reason_topics.csv", topics, () if topics else ("sentiment", "aspect", "reviews"))
    write_jsonl(tables / "reason_evidence.jsonl", reasons)
    index = [{
        **{field: row[field] for field in ("app_id", "review_id", "review_text", "recommended", "document_sentiment",
                                          "informativeness", "playtime_at_review", "playtime_group", "situation",
                                          "recommendation_disagreement", "hidden_negative_thread")},
        "aspect_sentiments": sorted({(rating["aspect"], rating["aspect_sentiment"]) for rating in row["aspects"]}),
        "negative_fragment_ids": [item["segment_id"] for item in row["segments"] if item["segment_sentiment"] == "negative"],
    } for row in sorted(reviews, key=review_key)]
    write_jsonl(tables / "review_index.jsonl", index)
    save_csv(tables / "game_review_ids.csv",
             [{"app_id": row["app_id"], "review_id": row["review_id"]} for row in game_rows])
    return {**data, "strict": metrics, "baseline": baseline, "examples": examples, "reason_topics": topics,
            "reason_phrases": phrases, "game": game, "game_id": game_id, "game_reviews": len(game_rows)}
