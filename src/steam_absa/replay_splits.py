"""Verify that the effective fit, validation and test reviews stay disjoint."""

from itertools import combinations
from pathlib import Path

from .artifacts import read_checked
from .audit import duplicate_text_key
from .config import ExperimentConfig


PARTITIONS = ("train", "validation", "test")


def partitions(rows: list[dict]) -> dict[str, set[str]]:
    result = {name: set() for name in PARTITIONS}
    for row in rows:
        split = row["split"]
        if split not in result:
            raise ValueError(f"unknown split {split!r}")
        ident = row["review_id"] if "review_id" in row else row["segment_id"].split(":")[1]
        result[split].add(str(ident))
    return result


def split_audit(name: str, sets: dict[str, set[str]], texts: dict[str, str]) -> tuple[dict, list[dict]]:
    result = {"experiment": name, **{part: len(sets[part]) for part in PARTITIONS}}
    evidence = []
    for left, right in combinations(PARTITIONS, 2):
        overlap = sets[left] & sets[right]
        left_texts = {texts[ident] for ident in sets[left] if texts[ident]}
        right_texts = {texts[ident] for ident in sets[right] if texts[ident]}
        duplicate = left_texts & right_texts
        comparison = f"{left}_{right}"
        result[f"{comparison}_id_overlap"] = len(overlap)
        result[f"{comparison}_text_overlap"] = len(duplicate)
        evidence.extend({"experiment": name, "comparison": comparison,
                         "reason": "review_id", "review_id": ident} for ident in sorted(overlap))
        evidence.extend({"experiment": name, "comparison": comparison,
                         "reason": "normalized_review_text", "review_id": ident}
                        for ident in sorted(sets[left] | sets[right]) if texts[ident] in duplicate)
    return result, evidence


def check_splits(config: ExperimentConfig, run_id: str, replay: dict, frozen: dict) -> tuple[list[dict], list[dict], dict]:
    def artifact(stage: str, name: str) -> list[dict]:
        path, meta = replay[stage]
        return read_checked(path / name, meta["artifacts_sha256"][name])

    h4 = replay["P2-06"][1]["source"]
    documents = partitions(read_checked(frozen["document_dir"] / "splits.jsonl", h4["p1_11_splits_sha256"]))
    fragment_rows = read_checked(frozen["prediction_dir"] / "evaluation_segments.jsonl",
                                 h4["p1_12_evaluation_segments_sha256"])
    fragments = partitions(fragment_rows)
    info = partitions(artifact("P2-02", "splits.jsonl"))
    representation = artifact("P2-08", "sample.jsonl")
    exclusions = artifact("P2-08", "exclusions.jsonl")
    vector_splits = partitions(representation + exclusions)
    kmeans_splits = partitions(representation)
    novelty_rows = [row for row in artifact("P2-09", "sample.jsonl")
                    if row["split"] != "train" or row["used_for_training"]]
    novelty = partitions(novelty_rows)

    reviews = read_checked(config.data_dir / "processed" / run_id / "reviews.jsonl", h4["processed_reviews_sha256"])
    texts = {str(row["review_id"]): duplicate_text_key(row["review_text_clean"]) for row in reviews}
    if len(reviews) != len(texts):
        raise ValueError("the corpus contains a repeated review_id")
    audits, evidence = [], []
    for name, sets in (
        ("P1-11 / A", documents), ("P1-12 / B", fragments), ("P2-02", info),
        ("P2-08 / TF-IDF, Word2Vec", vector_splits), ("P2-08 / K-Means", kmeans_splits), ("P2-09", novelty),
    ):
        audit, overlap = split_audit(name, sets, texts)
        audits.append(audit)
        evidence.extend(overlap)

    def ids(rows: list[dict]) -> set[str]:
        return {str(row["review_id"]) for row in rows}

    a = ids(artifact("P2-06", "experiment-a/fragments.jsonl"))
    b = ids(artifact("P2-06", "experiment-b/fragments.jsonl"))
    h1 = ids(artifact("P2-03", "test_fragments.jsonl"))
    c = ids(artifact("P2-07", "heldout_disagreements.jsonl"))
    gold = ids(artifact("P2-08", "gold_sample.jsonl"))
    novelty_test = ids(artifact("P2-09", "test_predictions.jsonl"))
    earlier = ids(artifact("P2-10", "earlier/reviews.jsonl"))
    later = ids(artifact("P2-10", "later/reviews.jsonl"))
    annotated = set.union(*(part for splits in (documents, info) for part in splits.values()))
    checks = {
        "p1_12_partitions_follow_p1_11": all(fragments[key] <= documents[key] for key in PARTITIONS),
        "p2_03_common_test": h1 <= fragments["test"] & info["test"],
        "p2_06_a_b_same_test": a == b and a <= fragments["test"] & documents["test"],
        "p2_07_confirmed_cases_in_test": c <= a,
        "p2_08_gold_in_test": gold <= kmeans_splits["test"] & fragments["test"],
        "p2_09_predictions_match_test": novelty_test == novelty["test"] <= fragments["test"],
        "p2_10_periods_disjoint_and_outside_supervised_splits": not (earlier & later or (earlier | later) & annotated),
    }
    segments = read_checked(config.data_dir / "processed" / run_id / "segments.jsonl",
                            replay["P2-08"][1]["source"]["segments_sha256"])
    normalized = {row["segment_id"]: duplicate_text_key(row["segment_text"]) for row in segments}
    for stage, rows in (("p1_12", fragment_rows), ("p2_08", representation), ("p2_09", novelty_rows)):
        text_sets = {
            part: {normalized[row["segment_id"]] for row in rows
                   if row["split"] == part and normalized[row["segment_id"]]}
            for part in PARTITIONS
        }
        checks[f"{stage}_fragment_texts_disjoint"] = all(
            text_sets[left].isdisjoint(text_sets[right]) for left, right in combinations(PARTITIONS, 2)
        )
    return audits, evidence, checks
