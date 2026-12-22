import subprocess
import tempfile
import unittest
from pathlib import Path

from steam_absa.config import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


class ScaffoldTests(unittest.TestCase):
    def test_paths_are_relative_to_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.yaml"
            path.write_bytes(CONFIG.read_bytes())
            config = load_config(path)
            self.assertEqual(config.data_dir, path.parent.resolve().parent / "data")
            self.assertEqual(config.results_dir, path.parent.resolve().parent / "results")
            self.assertEqual(config.part2_results_dir, path.parent.resolve().parent / "result")

    def test_boolean_app_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.yaml"
            path.write_text("app_id: true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "app_id"):
                load_config(path)

    def test_cli_loads_config_outside_project(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                ["steam-absa", "check-config", "--config", str(CONFIG)],
                cwd=directory, capture_output=True, text=True, check=True,
            )
        config = load_config(CONFIG)
        self.assertIn(f"app_id = {config.app_id}", result.stdout)
        self.assertIn(f"embedding_model = {config.embedding_model}", result.stdout)

    def test_invalid_yaml_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.yaml"
            path.write_text("app_id: [", encoding="utf-8")
            result = subprocess.run(
                ["steam-absa", "check-config", "--config", str(path)],
                capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(path), result.stderr)
        self.assertIn("ERROR", result.stderr)

    def test_cli_lists_pipeline_milestones(self):
        result = subprocess.run(["steam-absa", "stages"], capture_output=True, text=True, check=True)
        self.assertIn("P1-13", result.stdout)

    def test_report_requires_a_saved_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    "steam-absa", "report", "--config", str(CONFIG),
                    "--run-id", "missing-report-fixture", "--experiment-c-run", "saved",
                    "--report-app-id", "440", "--data-dir", directory,
                ],
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Final analysis report missing-report-fixture", result.stderr)
        self.assertIn("saved/summary.json", result.stderr)
