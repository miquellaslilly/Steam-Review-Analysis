import subprocess
import tempfile
import unittest
from pathlib import Path

from steam_absa.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class ScaffoldTests(unittest.TestCase):
    def test_paths_are_relative_to_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.toml"
            path.write_bytes((ROOT / "config.toml").read_bytes())
            config = load_config(path)
            self.assertEqual(config.data_dir, path.parent.resolve() / "data")
            self.assertEqual(config.results_dir, path.parent.resolve() / "results")

    def test_boolean_app_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.toml"
            path.write_text("app_id = true\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "app_id"):
                load_config(path)

    def test_cli_loads_config_outside_project(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                ["steam-absa", "check-config", "--config", str(ROOT / "config.toml")],
                cwd=directory, capture_output=True, text=True, check=True,
            )
        self.assertIn(f"app_id = {load_config(ROOT / 'config.toml').app_id}", result.stdout)

    def test_invalid_toml_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.toml"
            path.write_text("app_id = [", encoding="utf-8")
            result = subprocess.run(
                ["steam-absa", "check-config", "--config", str(path)],
                capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn(str(path), result.stderr)

    def test_cli_lists_pipeline_milestones(self):
        result = subprocess.run(["steam-absa", "stages"], capture_output=True, text=True, check=True)
        self.assertIn("P1-13", result.stdout)
