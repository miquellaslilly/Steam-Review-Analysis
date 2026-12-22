"""Fit the classical representations for P2-08 on training fragments only."""

import json
import logging
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz
from scipy.special import expit, log_expit
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from .artifacts import file_hash, json_bytes, write_bytes, write_jsonl
from .collect import locked


LOGGER = logging.getLogger(__name__)
NEGATIONS = {"no", "not", "nor", "never", "without", "cannot"}
STOP_WORDS = ENGLISH_STOP_WORDS - NEGATIONS
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
CONTRACTIONS = re.compile(r"\b([^\W\d_]+)n't\b")
EXPANSIONS = {"ca": "can", "wo": "will", "sha": "shall"}
TFIDF_SETTINGS = {"ngram_range": (1, 2), "min_df": 2, "max_features": 30000, "sublinear_tf": True}
WORD2VEC_SETTINGS = {"dimensions": 96, "window": 5, "min_count": 2, "negatives": 5,
                     "epochs": 4, "batch_size": 512, "learning_rate": 0.025, "final_learning_rate": 0.005,
                     "negative_sampling_power": 0.75}


@lru_cache(maxsize=131072)
def english_lemma(token: str) -> str:
    from simplemma import lemmatize

    return lemmatize(token, lang="en")


def classical_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    expanded = CONTRACTIONS.sub(lambda match: EXPANSIONS.get(match[1], match[1]) + " not", normalized)
    lemmas = (token if token in NEGATIONS or not token.isalpha() else english_lemma(token)
              for token in WORDS.findall(expanded) if len(token) > 1 and token not in STOP_WORDS)
    return [lemma for lemma in lemmas if len(lemma) > 1 and lemma not in STOP_WORDS]


def context_pairs(sentences: list[list[int]], window: int) -> tuple[np.ndarray, np.ndarray]:
    words = np.fromiter((word for sentence in sentences for word in sentence), dtype=np.int64)
    groups = np.repeat(np.arange(len(sentences), dtype=np.int32), [len(sentence) for sentence in sentences])
    center, context = [], []
    for step in range(1, min(window + 1, len(words))):
        same = groups[:-step] == groups[step:]
        left, right = words[:-step][same], words[step:][same]
        center.extend((left, right))
        context.extend((right, left))
    empty = np.empty(0, dtype=np.int64)
    return (np.concatenate(center), np.concatenate(context)) if center else (empty, empty)


def train_word2vec_batch(heads: np.ndarray, tails: np.ndarray, center: np.ndarray, context: np.ndarray,
                         samples: np.ndarray, step: float) -> float:
    inputs = heads[center]
    positive = tails[context]
    negative = tails[samples]
    positive_logits = np.einsum("nd,nd->n", inputs, positive)
    negative_logits = np.einsum("nd,nkd->nk", inputs, negative)
    keep = samples != context[:, None]
    positive_gradient = expit(-positive_logits)
    negative_gradient = -expit(negative_logits) * keep
    head_gradient = positive_gradient[:, None] * positive + np.einsum("nk,nkd->nd", negative_gradient, negative)
    np.add.at(heads, center, step * head_gradient)
    np.add.at(tails, context, step * positive_gradient[:, None] * inputs)
    updates = (step * negative_gradient[:, :, None] * inputs[:, None, :]).reshape(-1, inputs.shape[1])
    np.add.at(tails, samples.ravel(), updates)
    loss = -log_expit(positive_logits) - (log_expit(-negative_logits) * keep).sum(axis=1)
    return float(loss.sum(dtype=np.float64))


def fit_word2vec(tokens: list[list[str]], train: np.ndarray, seed: int,
                 settings: dict) -> tuple[np.ndarray, list[str], np.ndarray, list[float]]:
    counts = Counter(token for index in train for token in tokens[index])
    vocab = sorted(word for word, count in counts.items() if count >= settings["min_count"])
    indices = {word: index for index, word in enumerate(vocab)}
    encoded = [[indices[token] for token in sentence if token in indices] for sentence in tokens]
    center, context = context_pairs([encoded[index] for index in train], settings["window"])
    if len(vocab) < 2 or not len(center):
        raise ValueError("Word2Vec needs at least two words and one training context")
    dimensions = settings["dimensions"]
    epochs = settings["epochs"]
    rng = np.random.default_rng(seed)
    word_vectors = rng.uniform(-0.5 / dimensions, 0.5 / dimensions, (len(vocab), dimensions)).astype(np.float32)
    context_vectors = np.zeros_like(word_vectors)
    distribution = np.asarray([counts[word] ** settings["negative_sampling_power"] for word in vocab])
    distribution /= distribution.sum()
    losses = []
    for epoch in range(epochs):
        accumulated = 0.0
        order = rng.permutation(len(center))
        batch_size = settings["batch_size"]
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            fraction = (epoch + start / len(order)) / epochs
            step = settings["learning_rate"] * (1 - fraction) + settings["final_learning_rate"] * fraction
            negatives = rng.choice(len(vocab), size=(len(batch), settings["negatives"]), p=distribution)
            accumulated += train_word2vec_batch(word_vectors, context_vectors, center[batch], context[batch], negatives, step)
        losses.append(accumulated / len(center))
        LOGGER.info("Word2Vec epoch %d/%d loss=%.4f", epoch + 1, epochs, losses[-1])
    if not np.isfinite(word_vectors).all() or not np.isfinite(losses).all():
        raise ValueError("Word2Vec returned non-finite values")
    vectors = np.zeros((len(tokens), dimensions), dtype=np.float32)
    for index, words in enumerate(encoded):
        if words:
            vectors[index] = word_vectors[words].mean(axis=0)
    return normalize(vectors, copy=False), vocab, word_vectors, losses


def load_classical_cache(directory: Path, key: str) -> tuple[csr_matrix, np.ndarray, dict] | None:
    try:
        meta = json.loads((directory / "summary.json").read_bytes())
        expected = {"tfidf.npz", "tfidf_vocabulary.json", "word2vec.npy", "word_vectors.npz", "lemmas.jsonl"}
        if (meta["cache_key"] != key or set(meta["artifacts_sha256"]) != expected
                or any(file_hash(directory / name) != checksum for name, checksum in meta["artifacts_sha256"].items())):
            return None
        tfidf = load_npz(directory / "tfidf.npz")
        word2vec = np.load(directory / "word2vec.npy", allow_pickle=False)
        return tfidf, word2vec, meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


def classical_vectors(cache_root: Path, texts: list[str], ids: list[str], train: np.ndarray, source_hash: str,
                      seed: int) -> tuple[csr_matrix, np.ndarray, dict, bool]:
    settings = {
        "features": {"tfidf": TFIDF_SETTINGS, "word2vec": WORD2VEC_SETTINGS}, "seed": seed,
        "versions": {package: version(package) for package in ("simplemma", "numpy", "scipy", "scikit-learn")},
        "source_sha256": source_hash, "ids_sha256": sha256(json_bytes(ids)).hexdigest(),
        "train_sha256": sha256(json_bytes(train.tolist())).hexdigest(), "code_sha256": file_hash(Path(__file__)),
        "lemmatizer": "simplemma:en", "stop_words": "sklearn:english_except_negations",
        "word2vec": "cpu_numpy_skip-gram_with_negative_sampling_sgd_mean_input_vectors",
    }
    key = sha256(json_bytes(settings)).hexdigest()
    directory = cache_root / key[:16]
    with locked(directory):
        cached = load_classical_cache(directory, key)
        if cached is not None:
            LOGGER.info("P2-08 TF-IDF and Word2Vec cache hit: %s", directory)
            return (*cached, True)
        tokens = [classical_tokens(text) for text in texts]
        documents = [" ".join(words) for words in tokens]
        vectorizer = TfidfVectorizer(**TFIDF_SETTINGS, tokenizer=str.split, token_pattern=None,
                                     lowercase=False, dtype=np.float32, norm="l2")
        vectorizer.fit([documents[index] for index in train])
        tfidf = vectorizer.transform(documents)
        word2vec, vocab, words, losses = fit_word2vec(tokens, train, seed, WORD2VEC_SETTINGS)
        meta = {"cache_key": key, "settings": settings, "counts": {"fragments": len(texts), "train": len(train),
                                                                  "tfidf_features": tfidf.shape[1], "word2vec_vocab": len(vocab)},
                "word2vec_epoch_loss": losses}
        with TemporaryDirectory(dir=directory) as temp:
            pending = Path(temp)
            save_npz(pending / "tfidf.npz", tfidf)
            (pending / "tfidf_vocabulary.json").write_bytes(json_bytes({
                "terms": vectorizer.get_feature_names_out().tolist(), "idf": vectorizer.idf_.tolist(),
            }))
            np.save(pending / "word2vec.npy", word2vec, allow_pickle=False)
            np.savez_compressed(pending / "word_vectors.npz", terms=np.asarray(vocab), vectors=words)
            write_jsonl(pending / "lemmas.jsonl", ({"segment_id": ident, "tokens": words}
                                                  for ident, words in zip(ids, tokens, strict=True)))
            files = sorted(pending.iterdir())
            meta["artifacts_sha256"] = {path.name: file_hash(path) for path in files}
            for path in files:
                path.replace(directory / path.name)
            write_bytes(directory / "summary.json", json_bytes(meta))
    return tfidf, word2vec, meta, False
