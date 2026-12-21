import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from wsgiref.util import setup_testing_defaults

from steam_absa.aspect_review import load_review_runs, review_app
from steam_absa.collect import json_bytes, write_jsonl


class AspectReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.route = "/api/runs/dbscan/experiment"
        self.source = self.root / "cluster" / "sample" / "dbscan" / "experiment"
        self.source.mkdir(parents=True)
        write_jsonl(self.source / "clusters.jsonl", [
            {"cluster_id": -1, "size": 6, "is_noise": True, "keywords": [], "examples": []},
            {"cluster_id": 0, "size": 8, "is_noise": False, "keywords": ["camera"], "examples": []},
            {"cluster_id": 1, "size": 6, "is_noise": False, "keywords": ["soundtrack"], "examples": []},
        ])
        (self.source / "summary.json").write_bytes(json_bytes({
            "stage": "P1-09", "run_id": "sample", "algorithm": "dbscan",
            "created_at": "2026-12-21T16:00:00+00:00", "clusters": 2, "segments": 20,
            "noise_count": 6, "noise_fraction": 0.3,
        }))
        self.app = review_app(load_review_runs(self.root, "sample"))
        self.token = json.loads(self.request("/api/runs")[1])["token"]

    def request(self, path, *, payload=None, authenticated=True):
        environ = {}
        setup_testing_defaults(environ)
        environ["HTTP_HOST"] = "127.0.0.1:8765"
        environ["PATH_INFO"] = path
        if payload is not None:
            data = json_bytes(payload)
            environ.update(
                REQUEST_METHOD="POST", CONTENT_TYPE="application/json", CONTENT_LENGTH=str(len(data)),
                **{"wsgi.input": io.BytesIO(data), "HTTP_X_REVIEW_TOKEN": self.token if authenticated else ""},
            )
        status = []
        response = self.app(environ, lambda code, _: status.append(code))
        return status[0], b"".join(response)

    def test_saves_accepted_and_unnamed_clusters_for_the_original_run(self):
        before = (self.source / "clusters.jsonl").read_bytes()
        page = json.loads(self.request(self.route)[1])
        self.assertEqual([row["cluster_id"] for row in page["clusters"]], [0, 1])
        self.assertEqual(page["noise_count"], 6)
        self.assertFalse((self.root / "aspects").exists())
        self.assertEqual(self.request(self.route + "/decisions", payload={
            "cluster_id": 0, "revision": 0, "status": "accepted", "accepted_name": "Камера",
        })[0], "200 OK")
        self.assertEqual(self.request(self.route + "/decisions", payload={
            "cluster_id": 1, "revision": 0, "status": "no_theme",
        })[0], "200 OK")

        self.app = review_app(load_review_runs(self.root, "sample"))
        decisions = json.loads(self.request(self.route)[1])["clusters"]
        self.assertEqual([(r["accepted_name"], r["checked"]) for r in decisions], [("Камера", "yes"), (None, "yes")])
        table = list(csv.DictReader(io.StringIO(self.request(self.route + "/export.csv")[1].decode("utf-8-sig"))))
        self.assertEqual([(r["cluster_id"], r["accepted_name"]) for r in table], [("0", "Камера"), ("1", "")])
        self.assertEqual((self.source / "clusters.jsonl").read_bytes(), before)

    def test_rejects_stale_unknown_or_unconfirmed_requests(self):
        route = self.route + "/decisions"
        decision = {"cluster_id": 0, "revision": 0, "status": "accepted", "accepted_name": "Камера"}
        self.assertEqual(self.request(route, payload=decision, authenticated=False)[0], "403 Forbidden")
        self.assertEqual(self.request(route, payload={**decision, "cluster_id": -1})[0], "400 Bad Request")
        self.assertEqual(self.request(route, payload={**decision, "accepted_name": " "})[0], "400 Bad Request")
        self.assertEqual(self.request(route, payload=decision)[0], "200 OK")
        self.assertEqual(self.request(route, payload=decision)[0], "409 Conflict")
        self.assertEqual(self.request(route, payload={**decision, "revision": 1, "status": "pending"})[0], "200 OK")
        row = json.loads(self.request(self.route)[1])["clusters"][0]
        self.assertEqual((row["accepted_name"], row["checked"], row["revision"]), (None, "no", 2))
