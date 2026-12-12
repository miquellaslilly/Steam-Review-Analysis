"""Console entry point for the research pipeline."""

import argparse
import logging
from dataclasses import asdict, replace
from pathlib import Path

import yaml

from .config import load_config
from .collect import collect_corpus
from .steam import CollectionError


LOGGER = logging.getLogger(__name__)
STAGES = {
    "collect": ("P1-03", "Collect or replay a Steam review corpus"),
    "audit": ("P1-04", "Audit corpus quality"),
    "preprocess": ("P1-05..P1-06", "Clean and segment reviews"),
    "export-annotations": ("P1-07", "Export an annotation sample"),
    "import-annotations": ("P1-07", "Import reviewed annotations"),
    "embed": ("P1-08", "Generate embeddings"),
    "cluster": ("P1-09..P1-10", "Cluster segments and name aspects"),
    "train": ("P1-11..P1-12", "Train sentiment classifiers"),
    "run": ("P1-13", "Run the pipeline"),
    "extract": ("P1-14..P1-15", "Extract targets and reasons"),
    "evaluate": ("P2-01..P2-10", "Evaluate models and test hypotheses"),
    "report": ("P2-11..P2-12", "Generate the analysis report"),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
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
        if name == "collect":
            stage.add_argument("--review-limit", type=int, help="Override the corpus size")
            stage.add_argument("--run-id", help="Name the snapshot to create or resume")
            stage.add_argument("--offline", action="store_true", help="Rebuild from saved pages without network")
    args = parser.parse_args()

    if args.command == "stages":
        print("P1-01          check-config        Validate experiment settings")
        for name, (card, description) in STAGES.items():
            print(f"{card:<15}{name:<20}{description}")
        return

    try:
        config = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        LOGGER.error("%s: %s", args.config, error)
        raise SystemExit(2) from None

    if args.command == "check-config":
        for key, value in asdict(config).items():
            print(f"{key} = {value}")
        return

    if args.app_id is not None and args.app_id < 1:
        parser.error("--app-id must be an integer >= 1")
    app_id = args.app_id if args.app_id is not None else config.app_id
    data_dir = args.data_dir.resolve() if args.data_dir is not None else config.data_dir
    if args.command == "collect":
        if args.review_limit is not None and args.review_limit < 1:
            parser.error("--review-limit must be an integer >= 1")
        config = replace(
            config,
            review_limit=args.review_limit if args.review_limit is not None else config.review_limit,
            data_dir=data_dir,
        )
        single_app = app_id if args.app_id is not None or config.collection is None else None
        default_run = f"app-{single_app}-v1" if single_app else config.collection.catalog_id
        run_id = default_run if args.run_id is None else args.run_id
        try:
            collect_corpus(config, run_id=run_id, app_id=single_app, offline=args.offline)
        except (CollectionError, OSError, ValueError) as error:
            LOGGER.error("Collection %s: %s", run_id, error)
            raise SystemExit(1) from None
        except KeyboardInterrupt:
            LOGGER.info("Collection %s interrupted. Run the same command to resume.", run_id)
            raise SystemExit(130) from None
        return
    LOGGER.info("Stage placeholder: %s | app_id=%d | data_dir=%s", args.command, app_id, data_dir)
