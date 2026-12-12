import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from steam_absa.collect import collect_corpus, discover_games, json_bytes, offline_fetch
from steam_absa.config import load_config
from steam_absa.steam import DETAILS_URL, REVIEWS_URL, SEARCH_URL, CollectionError, SteamClient, review_page


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.yaml"


def search_payload(start, total, app_ids):
    html = "".join(
        f'<a class="search_result_row" href="/app/{app_id}/" data-ds-appid="{app_id}">'
        f'<span class="title">Game &amp; {app_id}</span></a>'
        for app_id in app_ids
    )
    return json_bytes({"success": 1, "start": start, "total_count": total, "results_html": html})


def record(review_id, recommended=True):
    return {
        "recommendationid": str(review_id), "review": f"Original\ntext {review_id} é",
        "voted_up": recommended, "language": "english", "timestamp_created": review_id,
        "author": {"playtime_forever": 0},
    }


def reviews_payload(records, cursor=None):
    return json_bytes({"response": {"reviews": records, "cursor": cursor}})


class CollectionTests(unittest.TestCase):
    def test_catalog_pagination_and_saved_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary, patch("steam_absa.collect.PAGE_SIZE", 2), patch(
            "steam_absa.steam.PAGE_SIZE", 2
        ):
            data_dir = Path(temporary)
            calls = []

            def fetch(endpoint, params):
                self.assertEqual(endpoint, SEARCH_URL)
                self.assertEqual(params["tags"], 1625)
                offset = params["start"]
                calls.append(offset)
                return search_payload(offset, 4, (2, 1) if offset == 0 else (1, 3))

            args = (data_dir, 1625, "US", "test")
            games = discover_games(*args, fetch)
            self.assertEqual(calls, [0, 2])
            self.assertEqual([game["app_id"] for game in games], [1, 2, 3])
            self.assertEqual(games[0]["title"], "Game & 1")
            self.assertEqual(discover_games(*args, offline_fetch), games)

    def test_resume_and_replay_multigame_corpus(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            config = load_config(CONFIG)
            config = replace(
                config, data_dir=data_dir, review_limit=5,
                collection=replace(config.collection, per_game_limit=3),
            )
            calls = []
            interrupted = True

            def fetch(endpoint, params):
                if endpoint == SEARCH_URL:
                    return search_payload(0, 3, (10, 20, 30))
                if endpoint == DETAILS_URL:
                    app = params["appids"]
                    return json_bytes({str(app): {"success": True, "data": {
                        "type": "demo" if app == 10 else "game",
                        "release_date": {"coming_soon": False},
                    }}})
                self.assertEqual(endpoint, REVIEWS_URL)
                request = json.loads(params["input_json"])
                key = (request["appid"], request["cursor"])
                calls.append(key)
                if key == (20, "a+/=") and interrupted:
                    raise KeyboardInterrupt
                return {
                    (20, "*"): reviews_payload([record(1), {"review": ""}], "a+/="),
                    (20, "a+/="): reviews_payload([record(1), record(2, False)], "b"),
                    (20, "b"): reviews_payload([record(3)], "c"),
                    (30, "*"): reviews_payload([record(1)], "d"),
                    (30, "d"): json_bytes({"response": {"query_summary": {"num_reviews": 0}}}),
                }[key]

            with patch("steam_absa.collect.SteamClient") as client:
                client.return_value.get.side_effect = fetch
                with self.assertRaises(KeyboardInterrupt):
                    collect_corpus(config, run_id="resume")
                raw_dir = data_dir / "raw"
                saved = {
                    path: (path.read_bytes(), path.stat().st_mtime_ns)
                    for path in raw_dir.rglob("*.json")
                }
                interrupted = False
                resumed = collect_corpus(config, run_id="resume")
                uninterrupted = collect_corpus(config, run_id="fresh")

            self.assertEqual(calls.count((20, "*")), 2)
            self.assertEqual(calls[:3], [(20, "*"), (20, "a+/="), (20, "a+/=")])
            for path, state in saved.items():
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), state)
            self.assertEqual(resumed["included"], 4)
            self.assertEqual(resumed["negative"], 1)
            self.assertEqual(resumed["received"], 6)
            self.assertEqual(resumed["duplicates"], 1)
            self.assertEqual(resumed["exclusions_by_reason"], {"duplicate_review_id": 1, "invalid_review_id": 1})
            self.assertEqual(resumed["stop_reason"], "source_exhausted")
            self.assertEqual(collect_corpus(config, run_id="resume", offline=True), resumed)

            path = data_dir / "normalized" / "resume" / "reviews.jsonl"
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertEqual([(row["app_id"], row["review_id"]) for row in rows],
                             [(20, "1"), (20, "2"), (20, "3"), (30, "1")])
            self.assertEqual(rows[0]["review_text"], record(1)["review"])
            self.assertIsNone(rows[0]["playtime_at_review"])
            self.assertEqual(rows[0]["playtime_forever"], 0)
            games = [json.loads(line) for line in path.with_name("games.jsonl").read_bytes().splitlines()]
            self.assertEqual(games[1]["status"], "excluded")
            self.assertEqual(games[1]["reason"], "not_a_game")
            fresh_path = data_dir / "normalized" / "fresh" / "reviews.jsonl"
            fresh_rows = [json.loads(line) for line in fresh_path.read_bytes().splitlines()]
            for row, fresh in zip(rows, fresh_rows, strict=True):
                self.assertEqual(row | {"raw_page": fresh["raw_page"]}, fresh)
            self.assertEqual(uninterrupted["games_included"], 2)

            with self.assertRaisesRegex(CollectionError, "settings differ"):
                collect_corpus(replace(config, review_limit=6), run_id="resume", offline=True)

    def test_collect_cli_offline_requires_a_saved_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                ["steam-absa", "collect", "--config", str(CONFIG), "--data-dir", temporary,
                 "--app-id", "440", "--offline"],
                capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 1)
        self.assertIn("no saved run named app-440-v1", result.stderr)

    def test_invalid_nonempty_page_is_not_end_of_pagination(self):
        with self.assertRaisesRegex(CollectionError, "repeated cursor"):
            review_page(json.loads(reviews_payload([record(1)], "previous")), {"previous"})
        with self.assertRaisesRegex(CollectionError, "missing or invalid Steam reviews list"):
            review_page({"response": {}}, {"*"})

    def test_http_retry_honors_retry_after_and_stops(self):
        error = HTTPError(REVIEWS_URL, 429, "rate limited", {"Retry-After": "9"}, None)
        with patch("steam_absa.steam.urlopen", side_effect=error) as request, patch(
            "steam_absa.steam.time.sleep"
        ) as sleep:
            with self.assertRaisesRegex(CollectionError, "exhausted retries"):
                SteamClient(0).get(REVIEWS_URL, {})
        self.assertEqual(request.call_count, 4)
        self.assertEqual([call.args for call in sleep.call_args_list], [(9.0,)] * 3)
