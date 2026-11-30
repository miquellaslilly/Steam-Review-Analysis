"""Read experiment settings from TOML."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    app_id: int
    language: str
    review_limit: int
    seed: int
    data_dir: Path
    results_dir: Path


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as stream:
        settings = tomllib.load(stream)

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
        data_dir=(path.parent / string("data_dir")).resolve(),
        results_dir=(path.parent / string("results_dir")).resolve(),
    )
