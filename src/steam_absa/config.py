"""Read experiment settings."""

import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
INFORMATIVENESS_CLASSES = ("low", "medium", "high")
DEFAULT_PLAYTIME_BOUNDARIES_HOURS = (2, 10, 50, 100)


@dataclass(frozen=True)
class CollectionConfig:
    tag_id: int
    tag_name: str
    region: str
    catalog_id: str
    per_game_limit: int
    request_delay: float


@dataclass(frozen=True)
class ClusteringConfig:
    k_candidates: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64)
    dbscan_min_samples: tuple[int, ...] = (5, 10, 20)
    dbscan_quantiles: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.35, 0.50, 0.60)
    tuning_sample_size: int = 8000
    score_sample_size: int = 2500
    cpu_threads: int = 4


@dataclass(frozen=True)
class SentimentConfig:
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    c_candidates: tuple[float, ...] = (0.1, 1.0, 10.0)
    bert_min_macro_f1_gain: float = 0.03
    aspect_threshold_candidates: tuple[float, ...] = (0.25, 0.35, 0.45, 0.55, 0.65)


@dataclass(frozen=True)
class InformativenessConfig:
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    c_candidates: tuple[float, ...] = (0.1, 1.0, 10.0)
    included_classes: tuple[str, ...] = ("medium", "high")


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
    embedding_model_revision: str | None = None
    embedding_batch_size: int = 32
    embedding_cpu_threads: int = 4
    clustering: ClusteringConfig = ClusteringConfig()
    sentiment: SentimentConfig = SentimentConfig()
    informativeness: InformativenessConfig = InformativenessConfig()
    part2_results_dir: Path = Path("result")
    playtime_boundaries_hours: tuple[int, ...] = DEFAULT_PLAYTIME_BOUNDARIES_HOURS
    novelty_min_known_support: int = 10


def load_informativeness(settings: object) -> InformativenessConfig:
    if not isinstance(settings, dict):
        raise ValueError("informativeness must be a mapping")
    defaults = InformativenessConfig()
    fractions = {}
    for key in ("validation_fraction", "test_fraction"):
        value = settings.get(key, getattr(defaults, key))
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError(f"informativeness.{key} must be between 0 and 1")
        fractions[key] = float(value)
    if sum(fractions.values()) >= 1:
        raise ValueError("informativeness must reserve part of the sample for training")
    candidates = settings.get("c_candidates", defaults.c_candidates)
    if not isinstance(candidates, (tuple, list)) or not candidates or any(
        type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in candidates
    ):
        raise ValueError("informativeness.c_candidates must be a non-empty list of positive numbers")
    classes = settings.get("included_classes", defaults.included_classes)
    if not isinstance(classes, (tuple, list)) or not classes or any(label not in INFORMATIVENESS_CLASSES for label in classes):
        raise ValueError("informativeness.included_classes must list one or more of low, medium, high")
    return InformativenessConfig(**fractions, c_candidates=tuple(sorted({float(value) for value in candidates})),
                                 included_classes=tuple(label for label in INFORMATIVENESS_CLASSES if label in classes))


def load_sentiment(settings: object) -> SentimentConfig:
    if not isinstance(settings, dict):
        raise ValueError("sentiment must be a mapping")
    defaults = SentimentConfig()
    fractions = {}
    for key in ("validation_fraction", "test_fraction", "bert_min_macro_f1_gain"):
        value = settings.get(key, getattr(defaults, key))
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError(f"sentiment.{key} must be between 0 and 1")
        fractions[key] = float(value)
    if fractions["validation_fraction"] + fractions["test_fraction"] >= 1:
        raise ValueError("sentiment must reserve part of the sample for training")
    values = settings.get("c_candidates", defaults.c_candidates)
    if not isinstance(values, (tuple, list)) or not values or any(
        type(value) not in (int, float) or not isfinite(value) or value <= 0 for value in values
    ):
        raise ValueError("sentiment.c_candidates must be a non-empty list of positive numbers")
    thresholds = settings.get("aspect_threshold_candidates", defaults.aspect_threshold_candidates)
    if not isinstance(thresholds, (tuple, list)) or not thresholds or any(
        type(value) not in (int, float) or not 0 < value < 1 for value in thresholds
    ):
        raise ValueError("sentiment.aspect_threshold_candidates needs probabilities between 0 and 1")
    return SentimentConfig(
        **fractions, c_candidates=tuple(sorted({float(value) for value in values})),
        aspect_threshold_candidates=tuple(sorted({float(value) for value in thresholds})),
    )


def load_clustering(settings: object) -> ClusteringConfig:
    if not isinstance(settings, dict):
        raise ValueError("clustering must be a mapping")
    defaults = ClusteringConfig()
    parsed = {}
    for key in ("k_candidates", "dbscan_min_samples", "dbscan_quantiles"):
        values = settings.get(key, getattr(defaults, key))
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f"clustering.{key} must be a non-empty list")
        for value in values:
            valid = (
                type(value) in (float, int) and 0 < value < 1
                if key == "dbscan_quantiles" else type(value) is int and value >= 2
            )
            if not valid:
                raise ValueError(f"invalid value in clustering.{key}: {value!r}")
        parsed[key] = tuple(sorted(set(values)))
    for key, minimum in (("tuning_sample_size", 3), ("score_sample_size", 3), ("cpu_threads", 1)):
        value = settings.get(key, getattr(defaults, key))
        if type(value) is not int or value < minimum:
            raise ValueError(f"clustering.{key} must be an integer >= {minimum}")
        parsed[key] = value
    return ClusteringConfig(**parsed)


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

    def integer(key: str, minimum: int, default: int | None = None) -> int:
        value = settings.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
        return value

    def string(key: str) -> str:
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    app_id = integer("app_id", 1)
    language = string("language")
    review_limit = integer("review_limit", 1)
    seed = integer("seed", 0)
    model = string("embedding_model")
    revision = string("embedding_model_revision") if "embedding_model_revision" in settings else None
    if revision is None and model == DEFAULT_EMBEDDING_MODEL:
        revision = DEFAULT_EMBEDDING_REVISION
    if revision is not None and (len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision)):
        raise ValueError("embedding_model_revision must be a full lowercase model commit hash")
    results_dir = (path.parent / string("results_dir")).resolve()
    playtime_boundaries = settings.get("playtime_boundaries_hours", DEFAULT_PLAYTIME_BOUNDARIES_HOURS)
    if (not isinstance(playtime_boundaries, (list, tuple)) or not playtime_boundaries
            or any(type(value) is not int or value < 1 for value in playtime_boundaries)
            or any(left >= right for left, right in zip(playtime_boundaries, playtime_boundaries[1:]))):
        raise ValueError("playtime_boundaries_hours must be a sorted list of distinct positive integers")
    part2_results_dir = (
        (path.parent / string("part2_results_dir")).resolve()
        if "part2_results_dir" in settings else results_dir.parent / "result"
    )
    return ExperimentConfig(
        app_id=app_id,
        language=language,
        review_limit=review_limit,
        seed=seed,
        embedding_model=model,
        data_dir=(path.parent / string("data_dir")).resolve(),
        results_dir=results_dir,
        collection=load_collection(settings["collection"]) if "collection" in settings else None,
        embedding_model_revision=revision,
        embedding_batch_size=integer("embedding_batch_size", 1, 32),
        embedding_cpu_threads=integer("embedding_cpu_threads", 1, 4),
        clustering=load_clustering(settings["clustering"]) if "clustering" in settings else ClusteringConfig(),
        sentiment=load_sentiment(settings["sentiment"]) if "sentiment" in settings else SentimentConfig(),
        informativeness=load_informativeness(settings["informativeness"])
        if "informativeness" in settings else InformativenessConfig(),
        part2_results_dir=part2_results_dir,
        playtime_boundaries_hours=tuple(playtime_boundaries),
        novelty_min_known_support=integer("novelty_min_known_support", 1, 10),
    )
