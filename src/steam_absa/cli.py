"""Console entry point for the research pipeline."""

import argparse
from dataclasses import asdict
from pathlib import Path

from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="steam-absa")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stages", help="List pipeline milestones from the specification")
    check = commands.add_parser("check-config", help="Validate and show experiment settings")
    check.add_argument("--config", type=Path, default=Path("config.toml"))
    args = parser.parse_args()

    if args.command == "stages":
        print("P1-01         Project setup and configuration")
        print("Planned stages:")
        print("P1-02..P1-06  Inspect Steam API, collect, audit, clean and segment reviews")
        print("P1-07..P1-10  Annotate, embed, cluster and name aspects")
        print("P1-11..P1-13  Classify sentiment and produce the core report")
        print("P1-14..P1-15  Extract targets and reasons with evidence")
        print("P2-01..P2-12  Evaluate hypotheses and reproduce experiments")
        return

    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{args.config}: {error}\n")
    for key, value in asdict(config).items():
        print(f"{key} = {value}")
