import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from steam_absa.audit import read_jsonl
from steam_absa.collect import json_bytes, write_jsonl
from steam_absa.config import load_config
from steam_absa.embed import embed_corpus, prepare_input


ROOT = Path(__file__).resolve().parents[1]


class EmbeddingTests(unittest.TestCase):
    def test_index_tracks_order_and_skipped_reviews(self):
        rows = [
            {"app_id": 1, "review_id": "1", "review_text_clean": "A first review"},
            {"app_id": 2, "review_id": "1", "review_text_clean": " "},
            {"app_id": 3, "review_id": "1", "review_text_clean": "A second review"},
        ]
        prepared = prepare_input(rows, "reviews")
        self.assertEqual(prepared.texts, ["A first review", "A second review"])
        self.assertEqual([json.loads(line)["vector_row"] for line in prepared.index.splitlines()], [0, 1])
        self.assertEqual(prepared.skipped, [{"app_id": 2, "review_id": "1", "kind": "reviews", "issue": "empty_text"}])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "embedding extra is required")
    def test_cache_uses_saved_vectors_and_invalidates_changed_input(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            config = replace(load_config(ROOT / "config/config.yaml"), data_dir=repo / "data",
                             results_dir=repo / "results")
            segment_dir = config.data_dir / "processed" / "test"
            summary_path = config.results_dir / "segment" / "test" / "summary.json"
            summary_path.parent.mkdir(parents=True)
            reviews = [
                {"app_id": 1, "review_id": "1", "review_text_clean": "B"},
                {"app_id": 1, "review_id": "2", "review_text_clean": "A"},
                {"app_id": 1, "review_id": "3", "review_text_clean": ""},
            ]
            segments = [
                {"app_id": 1, "review_id": "1", "segment_id": "1:1:1", "segment_number": 1, "segment_text": "B"},
                {"app_id": 1, "review_id": "2", "segment_id": "1:2:1", "segment_number": 1, "segment_text": "A"},
            ]

            def save_source() -> None:
                write_jsonl(segment_dir / "reviews.jsonl", reviews)
                write_jsonl(segment_dir / "segments.jsonl", segments)
                summary_path.write_bytes(json_bytes({
                    "reviews": len(reviews), "segments": len(segments),
                    "input_sha256": sha256((segment_dir / "reviews.jsonl").read_bytes()).hexdigest(),
                    "segments_sha256": sha256((segment_dir / "segments.jsonl").read_bytes()).hexdigest(),
                }))

            def encode(texts, _config, *, offline):
                self.assertIn("A", texts)
                return np.eye(len(texts), dtype=np.float32), {"B"}, {"dimension": len(texts)}

            save_source()
            with patch("steam_absa.embed.encode_texts", side_effect=encode) as encoder:
                first = embed_corpus(config, run_id="test")
                self.assertEqual(embed_corpus(config, run_id="test", offline=True), first)
                encoder.assert_called_once()
                self.assertEqual(first["reviews"], {"vectors": 2, "skipped": 1, "truncated": 1})
                self.assertEqual(first["unique_texts"], 2)

                cached = config.data_dir / "embeddings" / "runs" / "test" / first["cache_key"][:16]
                matrix = np.load(cached / "reviews.npy", allow_pickle=False)
                np.testing.assert_array_equal(matrix, [[0, 1], [1, 0]])
                self.assertEqual(read_jsonl(cached / "reviews_index.jsonl")[0]["review_id"], "1")

                (cached / "segments.npy").write_bytes(b"corrupt")
                self.assertEqual(embed_corpus(config, run_id="test"), first)
                self.assertEqual(encoder.call_count, 2)

                segments[0]["segment_text"] = "Changed"
                save_source()
                updated = embed_corpus(config, run_id="test")
                self.assertNotEqual(first["cache_key"], updated["cache_key"])
                self.assertEqual(encoder.call_count, 3)
