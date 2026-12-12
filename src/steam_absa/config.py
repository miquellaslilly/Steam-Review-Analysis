"""Read experiment settings."""

import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class CollectionConfig:
    tag_id: int
    tag_name: str
    region: str
    catalog_id: str
    per_game_limit: int
    request_delay: float


@dataclass(frozen=True)
class ExperimentConfig:
    app_id: int
    language: str
    review_limit: int
    seed: int
    embedding_model: str
    data_dir: Path
    results_dir: Path
    collection: CollectionConfig | None = None


def load_collection(settings: object) -> CollectionConfig:
    if not isinstance(settings, dict):
        raise ValueError("collection must be a mapping")
    for key in ("tag_id", "per_game_limit"):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(f"collection.{key} must be a positive integer")
    for key in ("tag_name", "region", "catalog_id"):
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"collection.{key} must be a non-empty string without surrounding whitespace")
    region = settings["region"]
    if len(region) != 2 or not region.isascii() or not region.isalpha():
        raise ValueError("collection.region must be a two-letter country code")
    delay = settings.get("request_delay", 2)
    if type(delay) not in (int, float) or delay < 0 or delay > 3600 or not isfinite(delay):
        raise ValueError("collection.request_delay must be a number from 0 to 3600")
    return CollectionConfig(
        settings["tag_id"], settings["tag_name"], region.upper(),
        settings["catalog_id"], settings["per_game_limit"], float(delay),
    )


def load_config(path: Path) -> ExperimentConfig:
    if path.suffix.lower() == ".toml":
        with path.open("rb") as stream:
            settings = tomllib.load(stream)
        settings.setdefault("embedding_model", DEFAULT_EMBEDDING_MODEL)
    else:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("configuration must be a mapping")

    def integer(key: str, minimum: int) -> int:
        value = settings.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return value

    def string(key: str) -> str:
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    return ExperimentConfig(
        app_id=integer("app_id", 1),
        language=string("language"),
        review_limit=integer("review_limit", 1),
        seed=integer("seed", 0),
        embedding_model=string("embedding_model"),
        data_dir=(path.parent / string("data_dir")).resolve(),
        results_dir=(path.parent / string("results_dir")).resolve(),
        collection=load_collection(settings["collection"]) if "collection" in settings else None,
    )
