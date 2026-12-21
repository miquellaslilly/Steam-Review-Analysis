"""Generate and cache CPU Sentence-BERT vectors for the processed corpus."""

import json
import logging
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from .artifacts import file_hash, json_bytes, read_jsonl, write_bytes
from .collect import locked, validate_id
from .config import ExperimentConfig

if TYPE_CHECKING:
    import numpy as np


LOGGER = logging.getLogger(__name__)
CACHE_VERSION = 1
INFERENCE_BLOCK = 2048


@dataclass
class EmbeddingInput:
    texts: list[str]
    index: bytes
    skipped: list[dict]


def prepare_input(rows: list[dict], kind: str) -> EmbeddingInput:
    text_field = "review_text_clean" if kind == "reviews" else "segment_text"
    keys = ("app_id", "review_id")
    if kind == "segments":
        keys += ("segment_id", "segment_number")
    texts = []
    index = []
    skipped = []
    seen = set()
    for row in rows:
        identity = {key: row[key] for key in keys}
        key = (identity["app_id"], identity["review_id"]) if kind == "reviews" else identity["segment_id"]
        if key in seen:
            raise ValueError(f"duplicate {kind} identifier: {key}")
        seen.add(key)
        text = row.get(text_field)
        if not isinstance(text, str):
            raise ValueError(f"expected a string in {text_field}: {identity}")
        if not text.strip():
            skipped.append({**identity, "kind": kind, "issue": "empty_text"})
            continue
        index.append(json_bytes({
            **identity, "vector_row": len(texts), "text_sha256": sha256(text.encode()).hexdigest(),
        }))
        texts.append(text)
    return EmbeddingInput(texts, b"".join(index), skipped)


def load_inputs(
    config: ExperimentConfig, run_id: str, app_id: int | None,
) -> tuple[dict[str, EmbeddingInput], dict[str, str]]:
    directory = config.data_dir / "processed" / run_id
    source = json.loads((config.results_dir / "segment" / run_id / "summary.json").read_bytes())
    inputs = {}
    hashes = {}
    for kind, checksum, count in (
        ("reviews", "input_sha256", "reviews"),
        ("segments", "segments_sha256", "segments"),
    ):
        path = directory / f"{kind}.jsonl"
        content = path.read_bytes()
        digest = sha256(content).hexdigest()
        if digest != source[checksum]:
            raise ValueError(f"processed corpus checksum mismatch: {path}")
        rows = read_jsonl(path, content=content)
        if len(rows) != source[count]:
            raise ValueError(f"processed corpus count differs from P1-06: {path}")
        if app_id is not None and any(row["app_id"] != app_id for row in rows):
            raise ValueError(f"{run_id} contains {kind} outside App ID {app_id}")
        inputs[kind] = prepare_input(rows, kind)
        hashes[kind] = digest
    return inputs, hashes


def encode_texts(
    texts: list[str], config: ExperimentConfig, *, offline: bool,
) -> tuple[np.ndarray, set[str], dict]:
    # The cache can be reopened without importing the model or the ML stack.
    try:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError("install the CPU embedding dependencies with uv sync --locked --extra embeddings") from error

    torch.set_num_threads(config.embedding_cpu_threads)
    model = SentenceTransformer(
        config.embedding_model,
        revision=config.embedding_model_revision,
        device="cpu",
        backend="torch",
        cache_folder=str(config.data_dir / "embeddings" / "models"),
        local_files_only=offline,
        trust_remote_code=False,
        token=False,
        model_kwargs={"use_safetensors": True},
    )
    dimension = model.get_sentence_embedding_dimension()
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("Sentence-BERT returned an invalid embedding dimension")
    max_tokens = model.max_seq_length
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Sentence-BERT returned an invalid token limit")

    vectors = np.empty((len(texts), dimension), dtype=np.float32)
    truncated = set()
    for start in range(0, len(texts), INFERENCE_BLOCK):
        batch = texts[start:start + INFERENCE_BLOCK]
        lengths = model.tokenizer(batch, truncation=False, return_length=True, verbose=False)["length"]
        truncated.update(text for text, length in zip(batch, lengths, strict=True) if length > max_tokens)
        encoded = model.encode(
            batch, batch_size=config.embedding_batch_size, device="cpu",
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        )
        if encoded.shape != (len(batch), dimension) or not np.isfinite(encoded).all():
            raise ValueError("Sentence-BERT returned invalid vectors")
        if not np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=1e-5):
            raise ValueError("Sentence-BERT returned vectors with an invalid norm")
        vectors[start:start + len(batch)] = encoded
        LOGGER.info("Sentence-BERT CPU: %d / %d unique texts", start + len(batch), len(texts))

    details = {
        "dimension": dimension,
        "max_tokens": max_tokens,
        "batch_size": config.embedding_batch_size,
        "cpu_threads": config.embedding_cpu_threads,
        "versions": {
            name: version(name) for name in ("numpy", "sentence-transformers", "torch", "transformers")
        },
    }
    return vectors, truncated, details


def cached_summary(path: Path, key: str) -> dict | None:
    try:
        summary = json.loads((path / "summary.json").read_bytes())
        if summary["cache_key"] != key:
            return None
        expected = {"reviews.npy", "segments.npy", "reviews_index.jsonl", "segments_index.jsonl", "exclusions.jsonl"}
        digests = summary["file_sha256"]
        if set(digests) != expected or any(file_hash(path / name) != digests[name] for name in expected):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return summary


def embedding_cache_settings(config: ExperimentConfig, inputs: dict[str, EmbeddingInput]) -> tuple[str, dict]:
    if not config.embedding_model_revision:
        raise ValueError("set embedding_model_revision to a full commit hash for the selected model")
    settings = {
        "cache_version": CACHE_VERSION,
        "model": config.embedding_model,
        "revision": config.embedding_model_revision,
        "backend": "torch", "device": "cpu", "normalized": True, "dtype": "float32",
        "index_sha256": {kind: sha256(source.index).hexdigest() for kind, source in inputs.items()},
    }
    key = sha256(json_bytes(settings)).hexdigest()
    return key, settings


def embed_corpus(config: ExperimentConfig, *, run_id: str, app_id: int | None = None, offline: bool = False) -> dict:
    summary, _ = load_or_embed_corpus(config, run_id=run_id, app_id=app_id, offline=offline)
    return summary


def load_or_embed_corpus(
    config: ExperimentConfig, *, run_id: str, app_id: int | None = None, offline: bool = False,
) -> tuple[dict, bool]:
    """Return the P1-08 manifest and whether it was loaded from the cache."""
    run_id = validate_id(run_id)
    inputs, source_hashes = load_inputs(config, run_id, app_id)
    key, settings = embedding_cache_settings(config, inputs)
    directory = config.data_dir / "embeddings" / "runs" / run_id / key[:16]
    with locked(directory):
        cached = cached_summary(directory, key)
        if cached is not None:
            LOGGER.info(
                "Embedding cache hit: %d review vectors and %d segment vectors in %s",
                cached["reviews"]["vectors"], cached["segments"]["vectors"], directory,
            )
            return cached, True

        texts = sorted({text for source in inputs.values() for text in source.texts}, key=lambda text: (len(text), text))
        if not texts:
            raise ValueError("no non-empty processed texts to embed")
        LOGGER.info("Embedding cache miss: %d unique texts on CPU", len(texts))
        vectors, truncated, details = encode_texts(texts, config, offline=offline)

        import numpy as np

        positions = {text: row for row, text in enumerate(texts)}
        summary = {
            "stage": "P1-08", "run_id": run_id, "cache_key": key, "settings": settings,
            "seed": config.seed, "unique_texts": len(texts), "source_sha256": source_hashes,
            "code_sha256": file_hash(Path(__file__)), **details,
        }
        with TemporaryDirectory(dir=directory) as temporary:
            pending = Path(temporary)
            for kind, source in inputs.items():
                indices = np.fromiter((positions[text] for text in source.texts), dtype=np.intp)
                np.save(pending / f"{kind}.npy", vectors[indices], allow_pickle=False)
                (pending / f"{kind}_index.jsonl").write_bytes(source.index)
                summary[kind] = {
                    "vectors": len(indices),
                    "skipped": len(source.skipped),
                    "truncated": sum(text in truncated for text in source.texts),
                }
            (pending / "exclusions.jsonl").write_bytes(
                b"".join(json_bytes(row) for source in inputs.values() for row in source.skipped)
            )
            files = sorted(pending.iterdir())
            summary["file_sha256"] = {path.name: file_hash(path) for path in files}
            for path in files:
                path.replace(directory / path.name)
            write_bytes(directory / "summary.json", json_bytes(summary))
    LOGGER.info(
        "Saved %d review vectors and %d segment vectors in %s",
        summary["reviews"]["vectors"], summary["segments"]["vectors"], directory,
    )
    return summary, False
