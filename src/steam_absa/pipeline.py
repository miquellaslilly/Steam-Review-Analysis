"""Orchestrate the independently runnable stages of the research core."""

import logging
import platform
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from .annotations import export_annotation_sample
from .artifacts import file_hash, json_bytes, publish_directory, read_jsonl, write_bytes
from .aspect_review import ReviewConflict, ReviewRun, load_review_runs
from .audit import audit_corpus
from .cluster import cluster_corpus
from .collect import collect_corpus, locked, validate_id
from .config import ExperimentConfig
from .embed import load_or_embed_corpus
from .preprocess import preprocess_corpus
from .segment import segment_corpus


LOGGER = logging.getLogger(__name__)


def reviewed_clusters(run: ReviewRun) -> dict:
    try:
        decisions = run.state()
    except ReviewConflict as error:
        raise ValueError(str(error)) from error
    counts = Counter()
    for row in run.list_clusters(decisions):
        status = row["status"]
        if row["checked"] == "yes" and status == "accepted" and row["accepted_name"]:
            counts["named"] += 1
        elif row["checked"] == "yes" and status == "no_theme" and not row["accepted_name"]:
            counts["no_theme"] += 1
        else:
            counts["pending"] += 1
    return {"named": counts["named"], "no_theme": counts["no_theme"], "pending": counts["pending"],
            "decisions_sha256": sha256(json_bytes(decisions)).hexdigest()}


def select_cluster_run(config: ExperimentConfig, run_id: str, app_id: int | None, algorithm: str,
                       selection: str | None, embedding: dict) -> tuple[ReviewRun, bool]:
    def compatible(run: ReviewRun) -> bool:
        source = run.summary["input"]
        return (source["embedding_cache_key"] == embedding["cache_key"]
                and source["vectors_sha256"] == embedding["file_sha256"]["segments.npy"]
                and source["segments_sha256"] == embedding["source_sha256"]["segments"])

    runs = load_review_runs(config.results_dir, run_id, required=False)
    if selection is not None:
        selected = runs.get(selection)
        if selected is None or selected.algorithm != algorithm or not compatible(selected):
            raise ValueError(f"P1-09 run {selection!r} does not match the selected corpus, algorithm and embedding cache")
        return selected, True
    candidates = [run for run in runs.values() if run.algorithm == algorithm and compatible(run)
                  and run.summary["seed"] == config.seed
                  and json_bytes(run.summary["settings"]) == json_bytes(asdict(config.clustering))]
    if candidates:
        return next((run for run in candidates if not reviewed_clusters(run)["pending"]), candidates[0]), True
    directory, _ = cluster_corpus(config, run_id=run_id, algorithm=algorithm, app_id=app_id)
    key = f"{algorithm}/{directory.name}"
    return load_review_runs(config.results_dir, run_id)[key], False


def publish(parent: Path, now: datetime, summary: dict, report: str, plot=None) -> Path:
    destination = parent / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(destination) as result:
        if plot is not None:
            plot.savefig(result / "overview.png", dpi=140)
        write_bytes(result / "summary.json", json_bytes(summary))
        write_bytes(result / "report.md", report.encode())
        lines = [f"{summary['created_at']} P1-13 {summary['run_id']} {summary['status']}"]
        lines.extend(f"{name} {entry['mode']} {entry['path']}" for name, entry in summary["stages"].items())
        write_bytes(result / "run.log", ("\n".join(lines) + "\n").encode())
    LOGGER.info("P1-13 %s: %s in %s", summary["run_id"], summary["status"], destination)
    return destination


def run_pipeline(
    config: ExperimentConfig, *, run_id: str, app_id: int | None = None, algorithm: str = "kmeans",
    cluster_run: str | None = None, workbook: Path | None = None, offline: bool = False,
    report_app_id: int | None = None,
) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    if workbook is not None and not workbook.is_file():
        raise ValueError(f"reviewed P1-07 workbook not found: {workbook}")
    now = datetime.now(UTC)
    parent = config.results_dir / "pipeline" / run_id
    normalized = config.data_dir / "normalized" / run_id
    stages = {}
    summary = {"stage": "P1-13", "run_id": run_id, "created_at": now.isoformat(), "seed": config.seed,
               "settings": {"app_id": app_id, "report_app_id": report_app_id, "algorithm": algorithm,
                            "review_limit": config.review_limit, "language": config.language,
                            "offline_requested": offline, "annotations": str(workbook) if workbook else None},
               "code_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in (
                   "pipeline.py", "pipeline_report.py", "config.py", "cli.py",
               )}, "versions": {"python": platform.python_version()}, "stages": stages}
    with locked(parent):
        def finish_pending(status: str, message: str) -> tuple[Path, dict]:
            summary.update(status=status, message=message)
            return publish(parent, now, summary, f"# Прогон {run_id} остановлен для ручной проверки\n\n{message}\n"), summary

        # A completed collection is replayed offline even on an ordinary second invocation.
        replay = offline or (normalized / "summary.json").is_file()
        collection = collect_corpus(config, run_id=run_id, app_id=app_id, offline=replay)
        stages["P1-03"] = {"mode": "replayed_raw" if replay else "collect_or_resume", "network_enabled": not replay,
                           "reviews": collection["included"], "raw_pages": collection["review_pages"],
                           "reviews_sha256": collection["reviews_sha256"], "path": str(normalized / "summary.json")}
        games = {row["app_id"]: row for row in read_jsonl(normalized / "games.jsonl") if row["status"] == "included"}
        scope = report_app_id if report_app_id is not None else app_id
        if scope is not None and scope not in games:
            raise ValueError(f"App ID {scope} has no collected reviews in {run_id}")

        audit = audit_corpus(config, run_id=run_id, app_id=app_id)
        stages["P1-04"] = {"mode": "audited", "reviews": audit["eligible"]["reviews"],
                           "path": str(config.results_dir / "audit" / run_id / "summary.json")}
        cleaned = preprocess_corpus(config, run_id=run_id, app_id=app_id)
        stages["P1-05"] = {"mode": "cleaned", "reviews": cleaned["reviews"],
                           "path": str(config.data_dir / "processed" / run_id / "reviews.jsonl")}
        segmented = segment_corpus(config, run_id=run_id, app_id=app_id)
        stages["P1-06"] = {"mode": "segmented", "segments": segmented["segments"],
                           "path": str(config.data_dir / "processed" / run_id / "segments.jsonl")}
        vectors, cache_hit = load_or_embed_corpus(config, run_id=run_id, app_id=app_id, offline=offline)
        cache_key = vectors["cache_key"]
        stages["P1-08"] = {"mode": "cache_hit" if cache_hit else "computed", "cache_key": cache_key,
                           "encoded_texts": 0 if cache_hit else vectors["unique_texts"],
                           "model": vectors["settings"]["model"], "revision": vectors["settings"]["revision"],
                           "path": str(config.data_dir / "embeddings" / "runs" / run_id / cache_key[:16] / "summary.json")}
        selected, reused = select_cluster_run(config, run_id, app_id, algorithm, cluster_run, vectors)
        review = reviewed_clusters(selected)
        stages["P1-09"] = {"mode": "reused" if reused else "clustered", "run": selected.key,
                           "groups": selected.summary["clusters"], "noise_fraction": selected.summary["noise_fraction"],
                           "path": str(config.results_dir / "cluster" / run_id / selected.key / "summary.json")}
        stages["P1-10"] = {"mode": "awaiting_review" if review["pending"] else "human_decisions_loaded", **review,
                           "path": str(selected.destination / "aspects.json")}
        if review["pending"]:
            return finish_pending("awaiting_cluster_review",
                                  f"В прогоне `{selected.key}` осталось проверить {review['pending']} групп. "
                                  f"Команда для проверки `steam-absa review-clusters --run-id {run_id}`. "
                                  "После проверки повторите запуск.")

        sample = export_annotation_sample(config, run_id=run_id, app_id=app_id)
        sample_path = config.data_dir / "annotations" / run_id / "sample_summary.json"
        stages["P1-07"] = {"mode": "sample_verified", "reviews": sample["reviews"], "path": str(sample_path)}
        if workbook is None:
            return finish_pending("awaiting_annotations", "Для обучения укажите проверенную книгу P1-07 через `--annotations`.")

        from .fragment_sentiment import score_fragments
        from .pipeline_report import pipeline_report, summarize_predictions
        from .sentiment import train_document_sentiment

        book_hash = file_hash(workbook)
        document_dir, document = train_document_sentiment(config, run_id=run_id, workbook=workbook, app_id=app_id)
        if document["source"]["annotation_sha256"] != book_hash:
            raise ValueError("P1-07 workbook changed during classifier training; rerun with the saved workbook")
        stages["P1-07"].update(mode="checked_labels_loaded", annotation_sha256=book_hash,
                               checked_reviews=document["source"]["confirmed_reviews"])
        stages["P1-11"] = {"mode": "trained", "model": document["selected_model"],
                           "path": str(document_dir / "summary.json")}
        prediction_dir, prediction = score_fragments(config, run_id=run_id, workbook=workbook,
                                                     document_run=document_dir.name, cluster_run=selected.key, app_id=app_id)
        if (prediction["source"]["annotations_sha256"] != book_hash
                or prediction["source"]["cluster"]["decisions_sha256"] != review["decisions_sha256"]):
            raise ValueError("human inputs changed during scoring; rerun with the final decisions and workbook")
        stages["P1-12"] = {"mode": "scored", "path": str(prediction_dir / "summary.json"),
                           "predictions": str(prediction_dir / "segments.jsonl"), **prediction["corpus"]}
        snapshot = summarize_predictions(prediction_dir, scope)
        summary["versions"].update(prediction["versions"])
        summary.update(status="complete", corpus_games=collection["games_included"],
                       report_scope={"app_id": scope, "game": games[scope].get("title") if scope else None, **snapshot},
                       document_metrics=document["models"][document["selected_model"]]["test"],
                       fragment_metrics=prediction["metrics"])
        report, plot = pipeline_report(summary)
        return publish(parent, now, summary, report, plot), summary
