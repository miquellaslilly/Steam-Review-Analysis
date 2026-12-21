"""Draw the fixed, reproducible P1-07 sample for human annotation."""

import json
import logging
import random
from collections import Counter, defaultdict
from .artifacts import json_bytes, read_checked, read_jsonl, write_bytes
from .audit import duplicate_text_key
from .collect import locked, validate_id
from .config import ExperimentConfig


LOGGER = logging.getLogger(__name__)
QUOTAS = {False: 75, True: 225}


def review_key(row: dict) -> tuple[int, str]:
    return row["app_id"], row["review_id"]


def select_reviews(rows: list[dict], seed: int, quotas: dict[bool, int]) -> list[dict]:
    rng = random.Random(seed)
    game_counts: Counter[int] = Counter()
    seen_texts: set[str] = set()
    selected = []
    positive_games = {row["app_id"] for row in rows if row["recommended"] is True}
    for recommendation, count in quotas.items():
        games = defaultdict(list)
        for row in sorted(rows, key=review_key):
            if row["recommended"] is recommendation:
                games[row["app_id"]].append((duplicate_text_key(row["review_text_clean"]), row))
        order = sorted(games)
        rng.shuffle(order)
        for game in order:
            rng.shuffle(games[game])
        priority = {game: index for index, game in enumerate(order)}
        for _ in range(count):
            for game in list(games):
                while games[game] and games[game][-1][0] in seen_texts:
                    games[game].pop()
                if not games[game]:
                    del games[game]
            if not games:
                raise ValueError(f"not enough distinct reviews for recommended={recommendation}")
            game = min(games, key=lambda app: (
                game_counts[app], not recommendation and app in positive_games, priority[app],
            ))
            text, row = games[game].pop()
            seen_texts.add(text)
            game_counts[game] += 1
            selected.append(row)
    return sorted(selected, key=review_key)


def export_annotation_sample(config: ExperimentConfig, *, run_id: str, app_id: int | None = None) -> dict:
    run_id = validate_id(run_id)
    processed = config.data_dir / "processed" / run_id
    source = json.loads((config.results_dir / "segment" / run_id / "summary.json").read_bytes())
    reviews = read_checked(processed / "reviews.jsonl", source["input_sha256"])
    segments = read_checked(processed / "segments.jsonl", source["segments_sha256"])
    if app_id is not None:
        reviews = [row for row in reviews if row["app_id"] == app_id]
    covered = {review_key(row) for row in segments}
    selected = select_reviews(
        [row for row in reviews if review_key(row) in covered], config.seed, QUOTAS,
    )
    selected_keys = {review_key(row) for row in selected}
    sample_segments = [row for row in segments if review_key(row) in selected_keys]
    games_path = config.data_dir / "normalized" / run_id / "games.jsonl"
    titles = {row["app_id"]: row.get("title") for row in read_jsonl(games_path)} if games_path.exists() else {}
    selected = [{**row, "game": titles.get(row["app_id"])} for row in selected]

    destination = config.data_dir / "annotations" / run_id
    summary = {
        "stage": "P1-07", "run_id": run_id, "seed": config.seed, "app_id": app_id,
        "reviews": len(selected), "segments": len(sample_segments),
        "games": len({row["app_id"] for row in selected}),
        "recommended": QUOTAS[True], "not_recommended": QUOTAS[False],
        "input_sha256": source["input_sha256"], "segments_sha256": source["segments_sha256"],
        "selection": "seeded_steam_recommendation_quotas_game_coverage_unique_clean_text",
    }
    outputs = {
        "sample_reviews.jsonl": b"".join(json_bytes(row) for row in selected),
        "sample_segments.jsonl": b"".join(json_bytes(row) for row in sample_segments),
        "sample_summary.json": json_bytes(summary),
    }
    with locked(destination):
        for name, content in outputs.items():
            path = destination / name
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"annotation sample already fixed with different content: {path}")
        for name, content in outputs.items():
            path = destination / name
            if not path.exists():
                write_bytes(path, content)
    LOGGER.info("Annotations %s: %d reviews across %d games; %d segments in %s",
                run_id, summary["reviews"], summary["games"], summary["segments"], destination)
    return summary
