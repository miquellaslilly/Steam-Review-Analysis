"""Build a reproducible corpus from a Steam catalog snapshot and raw review pages."""

import fcntl
import json
import logging
import os
import platform
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypeVar

from .config import ExperimentConfig
from .steam import (
    DETAILS_URL, PAGE_SIZE, REVIEWS_URL, SEARCH_URL, CollectionError, SteamClient,
    app_details, review_page, review_params, search_page,
)


LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = 1
T = TypeVar("T")
Fetch = Callable[[str, dict], bytes]


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            # Close before publishing so readers see the entire response.
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def locked(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CollectionError(f"another collection is using {directory}") from error
        yield


def snapshot(directory: Path, settings: dict) -> None:
    path = directory / "settings.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["settings"] != settings:
            raise CollectionError(f"settings differ in {directory}; choose a new ID")
    else:
        sources = Path(__file__).parent
        code = b"".join((sources / name).read_bytes() for name in (
            "cli.py", "collect.py", "config.py", "steam.py",
        ))
        write_bytes(path, json_bytes({
            "created_at": datetime.now(UTC).isoformat(),
            "code_sha256": sha256(code).hexdigest(),
            "versions": {"python": platform.python_version(), "PyYAML": version("PyYAML")},
            "settings": settings,
        }))


def cached_response(
    path: Path, fetch: Fetch, endpoint: str, params: dict, parse: Callable[[dict], T],
) -> tuple[T, str]:
    saved = path.exists()
    body = path.read_bytes() if saved else fetch(endpoint, params)
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise CollectionError("expected a JSON object")
        result = parse(payload)
    except (ValueError, CollectionError) as error:
        raise CollectionError(f"{path}: {error}") from error
    if not saved:
        write_bytes(path, body)
    return result, sha256(body).hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    write_bytes(path, b"".join(json_bytes(row) for row in rows))


def validate_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise CollectionError(f"invalid run or catalog ID: {value!r}")
    return value


def discover_games(data_dir: Path, tag_id: int, region: str, catalog_id: str, fetch: Fetch) -> list[dict]:
    directory = data_dir / "raw" / "catalogs" / validate_id(catalog_id)
    params = {
        "category1": 998, "tags": tag_id, "cc": region, "l": "english",
        "infinite": 1, "count": PAGE_SIZE,
    }
    settings = {"schema": SCHEMA_VERSION, "endpoint": SEARCH_URL, "params": params}
    with locked(directory):
        snapshot(directory, settings)
        catalog_path = directory / "candidates.jsonl"
        if catalog_path.exists():
            return [json.loads(line) for line in catalog_path.read_bytes().splitlines()]

        games: dict[int, dict] = {}
        pages = []
        seen_pages = set()
        offset = 0
        while True:
            path = directory / f"search-{offset:06d}.json"

            def parse(payload: dict) -> tuple[list[dict], int, tuple[str, ...]]:
                rows, total = search_page(payload, offset)
                signature = tuple(row["store_path"] for row in rows)
                if signature and signature in seen_pages:
                    raise CollectionError(f"repeated Steam catalog page at offset {offset}")
                return rows, total, signature

            (rows, total, signature), digest = cached_response(
                path, fetch, SEARCH_URL, {**params, "start": offset}, parse,
            )
            seen_pages.add(signature)
            source = path.relative_to(data_dir).as_posix()
            for row in rows:
                if row["app_id"] is not None:
                    games.setdefault(row["app_id"], {**row, "catalog_page": source})
            pages.append({
                "offset": offset, "rows": len(rows), "total_count": total,
                "source": source, "sha256": digest,
            })
            if len(pages) % 25 == 0:
                LOGGER.info("Steam catalog: %d rows processed, %d distinct App IDs", offset + len(rows), len(games))
            offset += len(rows)
            if offset >= total:
                break

        if not games:
            raise CollectionError("Steam returned no game candidates for the selected tag")
        ordered = [games[app_id] for app_id in sorted(games)]
        write_jsonl(directory / "pages.jsonl", pages)
        write_jsonl(catalog_path, ordered)
        LOGGER.info("Steam catalog %s: %d candidates in %d pages", catalog_id, len(games), len(pages))
        return ordered


def normalize_review(record: object, app_id: int, source: dict, language: str) -> dict:
    if not isinstance(record, dict):
        raise ValueError("review_is_not_an_object")
    review_id = record.get("recommendationid")
    if type(review_id) is int and review_id > 0:
        review_id = str(review_id)
    if not isinstance(review_id, str) or not re.fullmatch(r"[1-9][0-9]*", review_id):
        raise ValueError("invalid_review_id")
    review_text = record.get("review")
    if not isinstance(review_text, str) or not review_text.strip():
        raise ValueError("missing_review_text")
    recommended = record.get("voted_up")
    if type(recommended) is not bool:
        raise ValueError("invalid_recommendation")
    reported_language = record.get("language")
    if isinstance(reported_language, str) and reported_language and language not in (reported_language, "all"):
        raise ValueError("unexpected_language")
    author = record.get("author")
    if not isinstance(author, dict):
        author = {}

    def optional_int(fields: dict, key: str) -> int | None:
        value = fields.get(key)
        return value if type(value) is int and value >= 0 else None

    return {
        "app_id": app_id,
        "review_id": review_id,
        "review_text": review_text,
        "recommended": recommended,
        "language": reported_language if isinstance(reported_language, str) and reported_language else None,
        "playtime_at_review": optional_int(author, "playtime_at_review"),
        "playtime_forever": optional_int(author, "playtime_forever"),
        "timestamp_created": optional_int(record, "timestamp_created"),
        "timestamp_updated": optional_int(record, "timestamp_updated"),
        "votes_up": optional_int(record, "votes_up"),
        **source,
    }


def collect_game(
    app_id: int, limit: int, language: str, data_dir: Path, raw_dir: Path, fetch: Fetch,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    reviews: dict[str, dict] = {}
    exclusions: list[dict] = []
    pages: list[dict] = []
    cursor = "*"
    seen_cursors = {cursor}
    query_summary: dict = {}
    while len(reviews) < limit:
        path = raw_dir / "reviews" / str(app_id) / f"{len(pages) + 1:06d}.json"
        params = review_params(app_id, language, cursor, min(PAGE_SIZE, limit - len(reviews)))
        (records, next_cursor, summary), digest = cached_response(
            path, fetch, REVIEWS_URL, params, lambda payload: review_page(payload, seen_cursors),
        )
        if not pages:
            query_summary = summary
        source = path.relative_to(data_dir).as_posix()
        pages.append({
            "app_id": app_id, "raw_page": source, "sha256": digest, "received": len(records),
            "request": json.loads(params["input_json"]), "next_cursor": next_cursor,
        })
        for index, record in enumerate(records):
            row_source = {"raw_page": source, "raw_index": index}
            try:
                row = normalize_review(record, app_id, row_source, language)
                review_id = row["review_id"]
                if review_id in reviews:
                    raise ValueError("duplicate_review_id")
                if len(reviews) == limit:
                    raise ValueError("review_limit")
            except ValueError as error:
                review_id = record.get("recommendationid") if isinstance(record, dict) else None
                exclusions.append({
                    "app_id": app_id, "review_id": review_id, "reason": str(error), **row_source,
                })
            else:
                reviews[review_id] = row
        if next_cursor is None:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    timestamps = [row["timestamp_created"] for row in reviews.values() if row["timestamp_created"] is not None]
    positive = sum(row["recommended"] for row in reviews.values())
    stats = {
        "included": len(reviews), "positive": positive, "negative": len(reviews) - positive,
        "earliest": min(timestamps, default=None), "latest": max(timestamps, default=None),
        "received": sum(page["received"] for page in pages),
        "pages": len(pages), "stop_reason": "limit" if len(reviews) == limit else "empty_page",
        "api_query_summary": query_summary,
    }
    return list(reviews.values()), exclusions, pages, stats


def offline_fetch(endpoint: str, params: dict) -> bytes:
    raise CollectionError(f"offline replay needs a missing response from {endpoint}")


def collect_corpus(
    config: ExperimentConfig,
    *,
    run_id: str,
    app_id: int | None = None,
    offline: bool = False,
) -> dict:
    """Collect or replay a named run using the same immutable responses."""
    collection = config.collection
    if app_id is None and collection is None:
        app_id = config.app_id
    fetch = offline_fetch if offline else SteamClient(collection.request_delay if collection else 2).get

    data_dir = config.data_dir
    run_id = validate_id(run_id)
    raw_dir = data_dir / "raw" / "corpora" / run_id
    output = data_dir / "normalized" / run_id
    catalog = None
    if app_id is None:
        assert collection is not None
        catalog = {
            "id": collection.catalog_id, "tag_id": collection.tag_id,
            "tag_name": collection.tag_name, "region": collection.region,
        }
    settings = {
        "schema": SCHEMA_VERSION, "app_id": app_id, "language": config.language,
        "seed": config.seed, "review_limit": config.review_limit, "catalog": catalog,
        "reviews_endpoint": REVIEWS_URL,
        "per_game_limit": collection.per_game_limit if catalog else config.review_limit,
    }
    if offline and not (raw_dir / "settings.json").is_file():
        raise CollectionError(f"no saved run named {run_id}")

    with locked(raw_dir):
        snapshot(raw_dir, settings)
        if catalog:
            games = discover_games(data_dir, catalog["tag_id"], catalog["region"], catalog["id"], fetch)
            random.Random(config.seed).shuffle(games)
        else:
            games = [{"app_id": app_id}]
        reviews = []
        exclusions = []
        pages = []
        game_stats = []
        for game in games:
            current_id = game["app_id"]
            remaining = config.review_limit - len(reviews)
            if remaining == 0:
                game_stats.append({**game, "status": "not_sampled", "reason": "corpus_limit"})
                continue

            if catalog:
                path = raw_dir / "details" / f"{current_id}.json"
                params = {"appids": current_id, "cc": catalog["region"], "l": "english"}
                details, digest = cached_response(
                    path, fetch, DETAILS_URL, params, lambda payload: app_details(payload, current_id),
                )
                game = {
                    **game, **details, "details_page": path.relative_to(data_dir).as_posix(),
                    "title": details.get("title") or game["title"],
                    "details_sha256": digest,
                }
                if not details["eligible"]:
                    game_stats.append({**game, "status": "excluded"})
                    continue

            limit = min(remaining, settings["per_game_limit"])
            rows, rejected, game_pages, stats = collect_game(
                current_id, limit, config.language, data_dir, raw_dir, fetch,
            )
            reviews.extend(rows)
            exclusions.extend(rejected)
            pages.extend(game_pages)
            game_stats.append({**game, **stats, "status": "included" if rows else "no_reviews"})
            if rows:
                LOGGER.info("Steam app %d: %d reviews, corpus %d/%d",
                            current_id, len(rows), len(reviews), config.review_limit)

        positive = sum(row["recommended"] for row in reviews)
        corpus = b"".join(json_bytes(row) for row in reviews)
        exclusion_counts = Counter(row["reason"] for row in exclusions)
        summary = {
            "run_id": run_id, "settings": settings, "included": len(reviews),
            "positive": positive, "negative": len(reviews) - positive,
            "received": sum(page["received"] for page in pages), "rejected": len(exclusions),
            "duplicates": exclusion_counts["duplicate_review_id"],
            "exclusions_by_reason": dict(exclusion_counts),
            "review_pages": len(pages), "games_included": sum(row["status"] == "included" for row in game_stats),
            "games_checked": sum(row["status"] != "not_sampled" for row in game_stats),
            "games_in_catalog": len(games),
            "stop_reason": "corpus_limit" if len(reviews) == config.review_limit else "source_exhausted",
            "reviews_sha256": sha256(corpus).hexdigest(),
        }
        write_bytes(output / "reviews.jsonl", corpus)
        write_jsonl(output / "games.jsonl", game_stats)
        write_jsonl(output / "review_pages.jsonl", pages)
        write_jsonl(output / "exclusions.jsonl", exclusions)
        write_bytes(output / "summary.json", json_bytes(summary))
        if len(reviews) < config.review_limit:
            LOGGER.warning("Source exhausted with %d of %d requested reviews", len(reviews), config.review_limit)
        LOGGER.info("Corpus %s: %d reviews in %s", run_id, len(reviews), output)
        return summary
