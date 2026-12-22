"""Console entry point for the research pipeline."""

import argparse
import logging
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import BadZipFile

import yaml

from .annotations import export_annotation_sample
from .aspect_review import serve_review
from .audit import audit_corpus
from .cluster import cluster_corpus
from .collect import collect_corpus
from .config import ExperimentConfig, load_config
from .embed import embed_corpus
from .preprocess import preprocess_corpus
from .segment import segment_corpus
from .steam import CollectionError


LOGGER = logging.getLogger(__name__)
STAGES = {
    "collect": ("P1-03", "Collect or replay a Steam review corpus"),
    "audit": ("P1-04", "Audit corpus quality"),
    "preprocess": ("P1-05", "Minimally clean audited review text"),
    "segment": ("P1-06", "Split cleaned reviews into sentences"),
    "export-annotations": ("P1-07", "Export an annotation sample"),
    "import-annotations": ("P2-01", "Import confirmed informativeness and spam labels"),
    "embed": ("P1-08", "Generate embeddings"),
    "cluster": ("P1-09", "Cluster sentence embeddings"),
    "review-clusters": ("P1-10", "Open the local cluster review interface"),
    "train": ("P1-11", "Train and evaluate document sentiment classifiers"),
    "score-fragments": ("P1-12", "Train and apply sentence and aspect sentiment classifiers"),
    "run": ("P1-13", "Run the research core from Steam reviews to the report"),
    "extract": ("P1-14", "Extract explicit targets from aspect evidence"),
    "extract-reasons": ("P1-15", "Extract stated reasons with original quotes"),
    "train-informativeness": ("P2-02", "Train informativeness and save a separate review selection"),
    "compare-informativeness": ("P2-03", "Compare aspect analysis before and after the review filter"),
    "compare-recommendations": ("P2-04", "Measure associations between aspects and Steam recommendations"),
    "import-h2-review": ("P2-04", "Import the review of H2 evidence"),
    "analyze-playtime": ("P2-05", "Compare review aspects, sentiment and reasons by playtime"),
    "compare-sentiment": ("P2-06", "Compare document and fragment sentiment on shared held-out reviews"),
    "run-experiment-c": ("P2-07", "Join review evidence and show negative aspects hidden by the overall label"),
    "compare-representations": ("P2-08", "Compare TF-IDF, Word2Vec and Sentence-BERT with the same K-Means"),
    "detect-novelty": ("P2-09", "Evaluate One-Class SVM and Isolation Forest on rare aspects"),
    "evaluate": ("P2-10", "Repeat experiment C on adjacent review periods"),
    "report": ("P2-11", "Generate the synthesis, figures and original review evidence"),
    "reproduce": ("P2-12", "Replay the saved experiments and verify review-level splits"),
}
TEXT_STEPS = {
    "audit": audit_corpus,
    "preprocess": preprocess_corpus,
    "segment": segment_corpus,
    "export-annotations": export_annotation_sample,
}
STEP_LABELS = {
    "audit": "Audit",
    "preprocess": "Preprocess",
    "segment": "Segment",
    "export-annotations": "Annotation export",
    "import-annotations": "Annotation import",
    "embed": "Embedding",
    "cluster": "Clustering",
    "review-clusters": "Cluster review",
    "train": "Document sentiment",
    "train-informativeness": "Informativeness",
    "compare-informativeness": "H1 comparison",
    "compare-recommendations": "H2 comparison",
    "import-h2-review": "H2 review",
    "analyze-playtime": "H3 playtime analysis",
    "compare-sentiment": "H4 sentiment comparison",
    "run-experiment-c": "Experiment C",
    "compare-representations": "Representation comparison",
    "detect-novelty": "Novelty detection",
    "evaluate": "Temporal replication",
    "report": "Final analysis report",
    "reproduce": "Experiment replay",
    "score-fragments": "Fragment sentiment",
    "extract": "Aspect targets",
    "extract-reasons": "Aspect reasons",
    "run": "Pipeline",
    "collect": "Collection",
}
OPTIONAL_DEPENDENCIES = {
    "import-annotations": "Install workbook dependencies with uv sync --locked --extra sentiment",
    "train": "Install sentiment dependencies with uv sync --locked --extra sentiment",
    "train-informativeness": "Install classification dependencies with uv sync --locked --extra sentiment",
    "compare-informativeness": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "compare-recommendations": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "import-h2-review": "Install workbook dependencies with uv sync --locked --extra sentiment",
    "analyze-playtime": "Install plotting dependencies with uv sync --locked --extra sentiment",
    "compare-sentiment": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "run-experiment-c": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "compare-representations": "Install representation dependencies with make setup",
    "detect-novelty": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "evaluate": "Install evaluation dependencies with uv sync --locked --extra sentiment",
    "report": "Install report dependencies with uv sync --locked --extra sentiment",
    "reproduce": "Install the locked experiment dependencies with make setup",
    "score-fragments": "Install sentiment dependencies with uv sync --locked --extra sentiment",
    "run": "Install the pipeline extras embeddings, clustering and sentiment with uv sync --locked",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="steam-absa")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stages", help="List pipeline milestones from the specification")
    config_options = argparse.ArgumentParser(add_help=False)
    config_options.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    commands.add_parser("check-config", parents=[config_options], help="Validate and show experiment settings")
    for name, (_, description) in STAGES.items():
        stage = commands.add_parser(name, parents=[config_options], help=description, description=description)
        stage.add_argument("--app-id", type=int, help="Override the Steam App ID")
        stage.add_argument("--data-dir", type=Path, help="Override the data directory")
        if name in STEP_LABELS:
            stage.add_argument("--run-id", help="Name the Steam corpus snapshot")
        if name in ("collect", "run"):
            stage.add_argument("--review-limit", type=int, help="Override the corpus size")
            stage.add_argument("--offline", action="store_true", help="Rebuild from saved pages without network")
        if name == "embed":
            stage.add_argument("--offline", action="store_true", help="Use cached vectors or local model files")
        if name == "cluster":
            stage.add_argument("--algorithm", choices=("kmeans", "dbscan"), required=True)
        if name == "review-clusters":
            stage.add_argument("--port", type=int, default=8765, help="Local port for the review interface")
        if name in ("import-annotations", "train", "score-fragments"):
            stage.add_argument("--annotations", type=Path, required=True, help="Reviewed P1-07 .xlsx workbook")
        if name == "score-fragments":
            stage.add_argument("--document-run", required=True, help="P1-11 experiment timestamp")
            stage.add_argument("--cluster-run", required=True, help="Reviewed P1-10 run as algorithm/timestamp")
        if name in ("extract", "compare-sentiment", "detect-novelty"):
            stage.add_argument("--prediction-run", required=True, help="P1-12 experiment timestamp")
        if name in ("compare-sentiment", "detect-novelty"):
            stage.add_argument("--annotations", type=Path, help="Original P1-12 workbook if it has moved")
        if name == "compare-representations":
            stage.add_argument("--cluster-run", required=True, help="Reference P1-09 run as kmeans/<timestamp>")
            stage.add_argument("--prediction-run", help="P1-12 run for checked, held-out aspect labels")
            stage.add_argument("--annotations", type=Path, help="Original P1-12 workbook if it has moved")
        if name in ("extract-reasons", "compare-informativeness"):
            stage.add_argument("--target-run", required=True, help="P1-14 experiment timestamp")
        if name == "train-informativeness":
            stage.add_argument("--annotation-run", required=True, help="P2-01 import timestamp")
        if name == "compare-informativeness":
            stage.add_argument("--informativeness-run", required=True, help="P2-02 experiment timestamp")
            stage.add_argument("--annotations", type=Path, help="Original P1-12 workbook if it has moved")
        if name in ("compare-recommendations", "analyze-playtime"):
            stage.add_argument("--reason-run", required=True, help="P1-15 experiment timestamp")
        if name == "analyze-playtime":
            stage.add_argument("--informativeness-run", help="P2-02 experiment timestamp for informativeness statistics")
        if name == "run-experiment-c":
            stage.add_argument("--h2-run", required=True, help="P2-04 experiment timestamp")
            stage.add_argument("--playtime-run", required=True, help="P2-05 experiment timestamp")
            stage.add_argument("--h4-run", required=True, help="P2-06 experiment timestamp")
            stage.add_argument("--informativeness-run", help="P2-02 timestamp if not recorded in P2-05")
        if name in ("evaluate", "report"):
            stage.add_argument("--experiment-c-run", required=True, help="P2-07 experiment timestamp")
        if name == "report":
            stage.add_argument("--report-app-id", type=int, help="Game for the supplementary report")
        if name == "reproduce":
            stage.add_argument("--report-run", required=True, help="Reference P2-11 experiment timestamp")
            stage.add_argument("--annotations", type=Path, help="Original P1-12 workbook if it has moved")
        if name == "import-h2-review":
            stage.add_argument("--h2-run", required=True, help="P2-04 experiment timestamp")
            stage.add_argument("--annotations", required=True, type=Path, help="Completed review table (CSV or XLSX)")
            stage.add_argument("--accept-draft", action="store_true", help="Accept a preliminary review separately")
        if name == "run":
            stage.add_argument("--annotations", type=Path, help="Reviewed P1-07 .xlsx workbook")
            stage.add_argument("--cluster-run", help="Reviewed P1-10 run as algorithm/timestamp")
            stage.add_argument("--algorithm", choices=("kmeans", "dbscan"), help="Default: K-Means")
            stage.add_argument("--report-app-id", type=int, help="Limit the report to a game in the corpus")
    return parser


def run_pipeline_command(
    parser: argparse.ArgumentParser, args: argparse.Namespace, config: ExperimentConfig,
    run_id: str, app_id: int | None,
) -> None:
    from .pipeline import run_pipeline

    algorithm = args.algorithm
    if args.cluster_run:
        selected, separator, experiment = args.cluster_run.partition("/")
        if selected not in ("kmeans", "dbscan") or not separator or not experiment or "/" in experiment:
            parser.error("--cluster-run must be kmeans/<timestamp> or dbscan/<timestamp>")
        if algorithm is not None and algorithm != selected:
            parser.error("--algorithm must match --cluster-run")
        algorithm = selected
    if args.report_app_id is not None and args.report_app_id < 1:
        parser.error("--report-app-id must be an integer >= 1")
    directory, summary = run_pipeline(
        config, run_id=run_id, app_id=app_id, algorithm=algorithm or "kmeans",
        cluster_run=args.cluster_run, workbook=args.annotations, report_app_id=args.report_app_id,
        offline=args.offline,
    )
    if summary["status"] != "complete":
        LOGGER.warning("%s Report: %s", summary["message"], directory / "report.md")
        raise SystemExit(3)


def execute_stage(
    parser: argparse.ArgumentParser, args: argparse.Namespace, config: ExperimentConfig,
    run_id: str, single_app: int | None,
) -> None:
    if step := TEXT_STEPS.get(args.command):
        step(config, run_id=run_id, app_id=args.app_id)
        return
    match args.command:
        case "import-annotations":
            from .informativeness_annotations import import_informativeness_annotations

            import_informativeness_annotations(config, run_id=run_id, workbook=args.annotations, app_id=args.app_id)
        case "collect":
            collect_corpus(config, run_id=run_id, app_id=single_app, offline=args.offline)
        case "embed":
            embed_corpus(config, run_id=run_id, app_id=args.app_id, offline=args.offline)
        case "cluster":
            cluster_corpus(config, run_id=run_id, algorithm=args.algorithm, app_id=args.app_id)
        case "review-clusters":
            if not 1 <= args.port <= 65535:
                parser.error("--port must be between 1 and 65535")
            serve_review(config, run_id=run_id, port=args.port)
        case "train":
            from .sentiment import train_document_sentiment

            train_document_sentiment(config, run_id=run_id, workbook=args.annotations, app_id=single_app)
        case "train-informativeness":
            from .informativeness import train_informativeness

            train_informativeness(config, run_id=run_id, annotation_run=args.annotation_run, app_id=single_app)
        case "compare-informativeness":
            from .h1 import compare_informativeness

            compare_informativeness(config, run_id=run_id, target_run=args.target_run,
                                    informativeness_run=args.informativeness_run, workbook=args.annotations,
                                    app_id=args.app_id)
        case "compare-recommendations":
            from .h2 import compare_recommendations

            compare_recommendations(config, run_id=run_id, reason_run=args.reason_run, app_id=args.app_id)
        case "import-h2-review":
            from .h2_review import import_h2_review

            import_h2_review(config, run_id=run_id, h2_run=args.h2_run, file=args.annotations,
                             accept_draft=args.accept_draft)
        case "analyze-playtime":
            from .playtime import analyze_playtime

            analyze_playtime(config, run_id=run_id, reason_run=args.reason_run,
                             informativeness_run=args.informativeness_run, app_id=args.app_id)
        case "compare-sentiment":
            from .h4 import compare_sentiment

            compare_sentiment(config, run_id=run_id, prediction_run=args.prediction_run,
                              workbook=args.annotations, app_id=args.app_id)
        case "run-experiment-c":
            from .experiment_c import run_experiment_c

            run_experiment_c(config, run_id=run_id, h2_run=args.h2_run, playtime_run=args.playtime_run,
                             h4_run=args.h4_run, informativeness_run=args.informativeness_run, app_id=args.app_id)
        case "compare-representations":
            from .representations import compare_representations

            compare_representations(config, run_id=run_id, cluster_run=args.cluster_run, prediction_run=args.prediction_run,
                                    workbook=args.annotations, app_id=args.app_id)
        case "detect-novelty":
            from .novelty import evaluate_novelty

            evaluate_novelty(config, run_id=run_id, prediction_run=args.prediction_run,
                             workbook=args.annotations, app_id=args.app_id)
        case "evaluate":
            from .temporal import repeat_analysis

            repeat_analysis(config, run_id=run_id, experiment_c_run=args.experiment_c_run, app_id=args.app_id)
        case "report":
            from .final_report import build_final_report

            build_final_report(config, run_id=run_id, experiment_c_run=args.experiment_c_run,
                               app_id=args.report_app_id if args.report_app_id is not None else args.app_id)
        case "reproduce":
            from .replay import reproduce

            _, report = reproduce(config, run_id=run_id, report_run=args.report_run, workbook=args.annotations)
            if report["status"] != "complete":
                raise SystemExit(1)
        case "score-fragments":
            from .fragment_sentiment import score_fragments

            score_fragments(config, run_id=run_id, workbook=args.annotations, document_run=args.document_run,
                            cluster_run=args.cluster_run, app_id=single_app)
        case "extract":
            from .targets import extract_targets

            extract_targets(config, run_id=run_id, prediction_run=args.prediction_run, app_id=args.app_id)
        case "extract-reasons":
            from .reasons import extract_reasons

            extract_reasons(config, run_id=run_id, target_run=args.target_run, app_id=args.app_id)
        case "run":
            run_pipeline_command(parser, args, config, run_id, single_app)
        case _:
            raise AssertionError(f"unregistered pipeline step: {args.command}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    command = args.command
    if command == "stages":
        print("P1-01          check-config        Validate experiment settings")
        for name, (card, description) in STAGES.items():
            print(f"{card:<15}{name:<20}{description}")
        return
    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        LOGGER.error("%s: %s", args.config, error)
        raise SystemExit(2) from None
    if command == "check-config":
        for key, value in asdict(config).items():
            print(f"{key} = {value}")
        return

    if args.app_id is not None and args.app_id < 1:
        parser.error("--app-id must be an integer >= 1")
    app_id = args.app_id if args.app_id is not None else config.app_id
    data_dir = args.data_dir.resolve() if args.data_dir is not None else config.data_dir
    if command not in STEP_LABELS:
        LOGGER.info("Stage placeholder: %s | app_id=%d | data_dir=%s", command, app_id, data_dir)
        return

    review_limit = getattr(args, "review_limit", None)
    if review_limit is not None and review_limit < 1:
        parser.error("--review-limit must be an integer >= 1")
    config = replace(config, data_dir=data_dir, review_limit=review_limit or config.review_limit)
    if args.app_id is None and config.collection is not None:
        single_app, default_run = None, config.collection.catalog_id
    else:
        single_app, default_run = app_id, f"app-{app_id}-v1"
    run_id = args.run_id if args.run_id is not None else default_run
    try:
        execute_stage(parser, args, config, run_id, single_app)
    except (CollectionError, OSError, ValueError, KeyError) as error:
        LOGGER.error("%s %s: %s", STEP_LABELS[command], run_id, error)
        raise SystemExit(1) from None
    except (BadZipFile, RuntimeError) as error:
        stages = ("run", "score-fragments") if isinstance(error, BadZipFile) else ("run", "embed", "cluster")
        if command not in stages:
            raise
        LOGGER.error("%s %s: %s", STEP_LABELS[command], run_id, error)
        raise SystemExit(1) from None
    except ImportError as error:
        if command not in OPTIONAL_DEPENDENCIES:
            raise
        LOGGER.error("%s: %s", OPTIONAL_DEPENDENCIES[command], error)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        if command == "review-clusters":
            LOGGER.info("Cluster review stopped")
            return
        if command == "run":
            LOGGER.info("Pipeline %s interrupted; rerun to reuse saved stages", run_id)
        elif command == "collect":
            LOGGER.info("Collection %s interrupted. Run the same command to resume.", run_id)
        else:
            raise
        raise SystemExit(130) from None
