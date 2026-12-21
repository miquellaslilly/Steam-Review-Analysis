import tempfile
import unittest
from pathlib import Path

from steam_absa.artifacts import file_hash, publish_directory, read_checked, write_jsonl


class ArtifactTests(unittest.TestCase):
    def test_failed_publication_never_exposes_partial_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "results" / "experiment"
            with self.assertRaisesRegex(ValueError, "stage failed"):
                with publish_directory(run) as pending:
                    write_jsonl(pending / "ratings.jsonl", [{"aspect": "графика"}])
                    self.assertFalse(run.exists())
                    raise ValueError("stage failed")
            self.assertEqual(list(run.parent.iterdir()), [])

            rows = [{"aspect": "графика", "confidence": None}]
            with publish_directory(run) as pending:
                write_jsonl(pending / "ratings.jsonl", rows)
                self.assertFalse(run.exists())
            output = run / "ratings.jsonl"
            self.assertEqual(read_checked(output, file_hash(output)), rows)
