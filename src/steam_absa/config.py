"""Read experiment settings."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class ExperimentConfig:
    app_id: int
    language: str
    review_limit: int
    seed: int
    embedding_model: str
    data_dir: Path
    results_dir: Path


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
    )
