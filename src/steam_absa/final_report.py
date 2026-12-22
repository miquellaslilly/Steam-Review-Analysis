"""Publish the P2-11 synthesis from compatible, saved experiment runs."""

import json
import logging
import platform
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from .annotations import review_key
from .artifacts import file_hash, json_bytes, publish_directory, read_checked, read_jsonl, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig
from .experiment_c import checked_table, published_stage
from .h2 import checked_quote, save_csv
from .report_figures import draw_figures
from .report_tables import publish_tables
from .report_text import write_report


LOGGER = logging.getLogger(__name__)


def load_sources(config: ExperimentConfig, run_id: str, experiment_c_run: str) -> dict:
    experiment = published_stage(config, "P2-07", run_id, experiment_c_run)
    path, meta = experiment
    c = meta["source"]
    sources = {"P2-07": experiment}
    for stage, stamp in (("P2-02", c["p2_02"]["run"]), ("P2-04", c["p2_04_run"]),
                         ("P2-05", c["p2_05_run"]), ("P2-06", c["p2_06_run"])):
        sources[stage] = published_stage(config, stage, run_id, stamp)
    manifests = {stage: run[1] for stage, run in sources.items()}
    if (file_hash(sources["P2-04"][0] / "summary.json") != c["p2_04_summary_sha256"]
            or manifests["P2-02"]["artifacts_sha256"]["predictions.jsonl"] != c["p2_02"]["predictions_sha256"]
            or manifests["P2-05"]["artifacts_sha256"]["review_groups.jsonl"] != c["p2_05_groups_sha256"]
            or manifests["P2-06"]["artifacts_sha256"]["disagreements.jsonl"] != c["p2_06_disagreements_sha256"]):
        raise ValueError("the P2-02, P2-04, P2-05 and P2-06 artifacts must match experiment C")
    prediction = c["p1_lineage"]["p1_12_run"]
    predicate = {
        "P2-03": lambda s: s["p1_12_run"] == prediction and s["p2_02_run"] == c["p2_02"]["run"]
        and s["p2_02_selection_sha256"] == c["p2_02"]["selection_sha256"],
        "P2-08": lambda s: s["segments_sha256"] == c["p1_lineage"]["segments_sha256"]
        and (s["gold"] or {}).get("p1_12_run") == prediction,
        "P2-09": lambda s: s["p1_12_run"] == prediction
        and s["p1_06_fragments_sha256"] == c["p1_lineage"]["segments_sha256"],
        "P2-10": lambda s: s["p2_07_run"] == experiment_c_run
        and s["p2_07_summary_sha256"] == file_hash(path / "summary.json"),
    }
    for stage, match in predicate.items():
        root = config.part2_results_dir / stage.lower() / run_id
        for folder in sorted(root.glob("*/summary.json"), reverse=True):
            candidate = json.loads(folder.read_bytes())
            expected_scope = stage == "P2-10" or candidate["app_id"] == meta["app_id"]
            if candidate["run_id"] == run_id and candidate["stage"] == stage and expected_scope and match(candidate["source"]):
                sources[stage] = (folder.parent, candidate)
                break
        if stage not in sources and stage != "P2-10":
            raise ValueError(f"no compatible {stage} run exists for P2-07 {experiment_c_run}")
    return sources


def load_clusters(config: ExperimentConfig, run_id: str, representation: dict,
                  dbscan_run: str | None = None) -> list[tuple[Path, dict]]:
    source = representation["source"]
    path = config.results_dir / "cluster" / run_id
    algorithm, stamp = source["p1_09_run"].split("/")
    km = path / algorithm / validate_id(stamp) / "summary.json"
    if algorithm != "kmeans" or file_hash(km) != source["p1_09_summary_sha256"]:
        raise ValueError("P1-09 K-Means differs from P2-08")
    kmeans = json.loads(km.read_bytes())
    candidates = ([path / "dbscan" / validate_id(dbscan_run) / "summary.json"] if dbscan_run
                  else sorted((path / "dbscan").glob("*/summary.json"), reverse=True))
    for candidate in candidates:
        dbscan = json.loads(candidate.read_bytes())
        if (dbscan["algorithm"] == "dbscan" and dbscan["run_id"] == run_id
                and dbscan["input"] == kmeans["input"] and dbscan["segments"] == kmeans["segments"]):
            return [(km.parent, kmeans), (candidate.parent, dbscan)]
    raise ValueError("no P1-09 DBSCAN run matches the K-Means embedding snapshot")


def load_audit(h2: tuple[Path, dict]) -> tuple[Path, dict] | None:
    path, meta = h2
    for branch in ("human-review", "review"):
        for file in sorted((path / branch).glob("*/summary.json"), reverse=True):
            audit = json.loads(file.read_bytes())
            if (audit["h2_run"] == path.name and audit["run_id"] == meta["run_id"]
                    and audit["sample_sha256"] == meta["artifacts_sha256"]["review_sample.jsonl"]):
                return file.parent, audit
    return None


def export(source: tuple[Path, dict], artifact: str, output: Path) -> None:
    path, meta = source
    content = (path / artifact).read_bytes()
    if sha256(content).hexdigest() != meta["artifacts_sha256"][artifact]:
        raise ValueError(f"checksum mismatch: {path / artifact}")
    write_bytes(output, content)


def error_evidence(sources: dict, audit: tuple[Path, dict] | None, reviews: list[dict],
                   tables: Path) -> dict:
    originals = {review_key(row): row["review_text"] for row in reviews}
    if audit:
        errors = read_checked(audit[0] / "errors.jsonl", audit[1]["artifacts_sha256"]["errors.jsonl"])
        if any(originals[review_key(row)] != row["review_text"]
               or (row["quote_present"] == "yes" and row["evidence"] not in row["review_text"]) for row in errors):
            raise ValueError("a P2-04 audit observation differs from the original review")
        export(audit, "judgments.jsonl", tables / "h2_review_judgments.jsonl")
    else:
        errors = []
    write_jsonl(tables / "h2_errors.jsonl", errors)
    h4, h4_meta = sources["P2-06"]
    fragments = read_checked(h4 / "experiment-b/fragments.jsonl", h4_meta["artifacts_sha256"]["experiment-b/fragments.jsonl"])
    h4_errors = [row for row in fragments if row["gold_sentiment"] != row["predicted_sentiment"]]
    for row in h4_errors:
        checked_quote(row, originals[review_key(row)])
    write_jsonl(tables / "fragment_errors.jsonl", h4_errors)
    return {"audit": audit[1] if audit else None, "h2": errors, "fragments": h4_errors}


def build_final_report(config: ExperimentConfig, *, run_id: str, experiment_c_run: str,
                       app_id: int | None = None, dbscan_run: str | None = None) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    sources = load_sources(config, run_id, experiment_c_run)
    metas = {key: value[1] for key, value in sources.items()}
    cluster_sources = load_clusters(config, run_id, metas["P2-08"], dbscan_run)
    audit = load_audit(sources["P2-04"])
    c_path, c = sources["P2-07"]
    reviews = read_checked(c_path / "reviews.jsonl", c["artifacts_sha256"]["reviews.jsonl"])
    if not reviews or len(reviews) != c["cohorts"]["full"]["reviews"] or len({review_key(row) for row in reviews}) != len(reviews):
        raise ValueError("P2-07 review coverage differs from its manifest")
    games = Counter(row["app_id"] for row in reviews)
    if app_id is not None and app_id not in games:
        raise ValueError(f"App ID {app_id} is absent from the P2-07 run")
    selected_game = app_id or (config.app_id if config.app_id in games else min(games, key=lambda x: (-games[x], x)))
    catalogue = config.data_dir / "normalized" / run_id / "games.jsonl"
    title = next((row["title"] for row in read_jsonl(catalogue) if row["app_id"] == selected_game), None) if catalogue.exists() else None
    h3_path, h3 = sources["P2-05"]
    _, playtime = checked_table(h3_path / "aspects.csv", h3["artifacts_sha256"]["aspects.csv"])
    cluster_metrics = [{field: meta[field] for field in ("algorithm", "segments", "clusters", "noise_count",
                        "noise_fraction", "silhouette", "silhouette_scored_segments")} for _, meta in cluster_sources]
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-11" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    source_entries = {key: {"run": artifact.name, "summary_sha256": file_hash(artifact / "summary.json"),
                           "seed": meta["seed"], "versions": meta["versions"]} for key, (artifact, meta) in sources.items()}
    summary = {
        "stage": "P2-11", "status": "complete", "run_id": run_id, "created_at": now.isoformat(),
        "app_id": c["app_id"], "report_app_id": selected_game, "report_game_title": title, "seed": c["seed"],
        "reviews": len(reviews), "games": len(games), "sources": source_entries,
        "cluster_sources": {meta["algorithm"]: {"run": path.name, "summary_sha256": file_hash(path / "summary.json")}
                            for path, meta in cluster_sources},
        "audit_source": {"run": audit[0].name, "summary_sha256": file_hash(audit[0] / "summary.json")}
        if audit else None,
        "versions": {"python": platform.python_version(), **{item: version(item) for item in ("steam-absa", "matplotlib", "numpy")}},
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("final_report.py", "report_tables.py", "report_figures.py", "report_text.py")},
    }
    with publish_directory(directory) as pending:
        tables, figures = pending / "tables", pending / "figures"
        tables.mkdir()
        figures.mkdir()
        errors = error_evidence(sources, audit, reviews, tables)
        data = publish_tables(pending, reviews, errors["h2"], selected_game)
        draw_figures(figures, tables, data, playtime, h3, metas["P2-06"], metas["P2-02"], cluster_metrics)
        save_csv(tables / "clustering.csv", cluster_metrics)
        for stage, files in {
            "P2-02": {"test_predictions.jsonl": "tables/informativeness_test.jsonl"},
            "P2-03": {"comparison.csv": "tables/filter_comparison.csv", "comparison.png": "figures/09_filter_comparison.png",
                      "test_fragments.jsonl": "tables/filter_test_fragments.jsonl"},
            "P2-04": {"associations.csv": "tables/h2_associations.csv", "situations.csv": "tables/h2_situations.csv",
                      "association_quotes.jsonl": "tables/h2_association_quotes.jsonl"},
            "P2-05": {"groups.csv": "tables/playtime_groups.csv", "aspects.csv": "tables/playtime_aspects.csv",
                      "reason_counts.csv": "tables/playtime_reasons.csv"},
            "P2-06": {"comparison.csv": "tables/sentiment_comparison.csv", "disagreements.jsonl": "tables/sentiment_disagreements.jsonl",
                      "experiment-a/reviews.jsonl": "tables/document_test.jsonl", "experiment-a/fragments.jsonl": "tables/fragment_test_a.jsonl",
                      "experiment-b/fragments.jsonl": "tables/fragment_test_b.jsonl"},
            "P2-07": {"negative_threads.jsonl": "tables/negative_threads.jsonl", "heldout_disagreements.jsonl": "tables/heldout_disagreements.jsonl"},
            "P2-08": {"comparison.csv": "tables/representations.csv", "comparison.png": "figures/10_representations.png",
                      "examples.jsonl": "tables/representation_examples.jsonl", "gold_sample.jsonl": "tables/representation_gold.jsonl"},
            "P2-09": {"metrics.csv": "tables/novelty_metrics.csv", "precision_recall.png": "figures/12_novelty.png",
                      "examples.jsonl": "tables/novelty_examples.jsonl", "test_predictions.jsonl": "tables/novelty_test.jsonl",
                      "rare_aspects.csv": "tables/rare_aspects.csv"},
            "P2-10": {"comparison.csv": "tables/temporal_comparison.csv", "comparison.png": "figures/temporal_comparison.png",
                      "examples.jsonl": "tables/temporal_examples.jsonl", "by_game.csv": "tables/temporal_by_game.csv"},
        }.items():
            if stage in sources:
                for original, relative in files.items():
                    export(sources[stage], original, pending / relative)
        summary["applied"] = {"baseline": data["baseline"], "associations": data["strict"]}
        summary["audit_errors"] = len(errors["h2"])
        write_report(pending, summary, data, metas, errors, reviews, cluster_metrics)
        write_bytes(pending / "run.log", (
            f"{summary['created_at']} P2-11 {run_id} reviews={len(reviews)} report_app_id={selected_game}\n"
        ).encode())
        summary["artifacts_sha256"] = {str(item.relative_to(pending)): file_hash(item)
                                       for item in sorted(pending.rglob("*")) if item.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-11 %s: %d reviews, %d games, report saved to %s", run_id, len(reviews), len(games), directory)
    return directory, summary
