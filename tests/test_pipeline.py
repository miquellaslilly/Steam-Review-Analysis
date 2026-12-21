import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from steam_absa.collect import json_bytes
from steam_absa.config import load_config
from steam_absa.embed import file_hash
from steam_absa.pipeline import run_pipeline
from steam_absa.steam import REVIEWS_URL


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(all(find_spec(name) for name in ("numpy", "matplotlib", "scipy", "sklearn")),
                     "clustering extra is required")
class PipelineTests(unittest.TestCase):
    def test_pipeline_resumes_with_no_network_or_encoding_and_waits_for_human_review(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = replace(load_config(ROOT / "config/config.yaml"), data_dir=root / "data",
                             results_dir=root / "results", review_limit=12)
            records = [{"recommendationid": str(index), "review": f"The platforming challenge number {index}.",
                        "voted_up": index % 2 == 0, "language": "english", "author": {"playtime_forever": 6}}
                       for index in range(1, 13)]

            def fetch(endpoint, params):
                self.assertEqual(endpoint, REVIEWS_URL)
                return json_bytes({"response": {"reviews": records, "cursor": "next"}})

            def encode(texts, _config, *, offline):
                self.assertFalse(offline)
                vectors = np.random.default_rng(42).normal(size=(len(texts), 4)).astype(np.float32)
                return vectors, set(), {"dimension": 4}

            with patch("steam_absa.collect.SteamClient") as client, patch("steam_absa.embed.encode_texts", side_effect=encode) as encoder:
                client.return_value.get.side_effect = fetch
                first_dir, first = run_pipeline(config, run_id="sample", app_id=20)
                raw = config.data_dir / "raw/corpora/sample/reviews/20/000001.json"
                raw_snapshot = (raw.stat().st_mtime_ns, file_hash(raw))
                embedding = Path(first["stages"]["P1-08"]["path"]).with_name("segments.npy")
                embedding_snapshot = (embedding.stat().st_mtime_ns, file_hash(embedding))
                second_dir, second = run_pipeline(config, run_id="sample", app_id=20)
                client.return_value.get.assert_called_once()
                encoder.assert_called_once()

            self.assertNotEqual(first_dir, second_dir)
            self.assertEqual({first["status"], second["status"]}, {"awaiting_cluster_review"})
            self.assertEqual([run["stages"]["P1-03"]["mode"] for run in (first, second)],
                             ["collect_or_resume", "replayed_raw"])
            self.assertFalse(second["stages"]["P1-03"]["network_enabled"])
            self.assertEqual([run["stages"]["P1-08"]["mode"] for run in (first, second)], ["computed", "cache_hit"])
            self.assertEqual(second["stages"]["P1-08"]["encoded_texts"], 0)
            self.assertEqual(first["stages"]["P1-09"]["run"], second["stages"]["P1-09"]["run"])
            self.assertEqual(second["stages"]["P1-09"]["mode"], "reused")
            self.assertFalse(Path(second["stages"]["P1-10"]["path"]).exists())
            self.assertEqual((raw.stat().st_mtime_ns, file_hash(raw)), raw_snapshot)
            self.assertEqual((embedding.stat().st_mtime_ns, file_hash(embedding)), embedding_snapshot)
