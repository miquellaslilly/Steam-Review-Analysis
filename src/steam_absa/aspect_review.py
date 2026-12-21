"""Review P1-09 clusters and record human decisions for P1-10."""

import csv
import io
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from .artifacts import json_bytes, read_jsonl, write_bytes
from .collect import locked, validate_id
from .config import ExperimentConfig
from .steam import CollectionError


LOGGER = logging.getLogger(__name__)
ALGORITHMS = {"kmeans": "K-Means", "dbscan": "DBSCAN"}
STATES = {"pending", "accepted", "no_theme"}
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class ReviewConflict(Exception):
    """The cluster was changed after the current view was loaded."""


class ReviewServer(ThreadingMixIn, WSGIServer):
    """Keep browser preconnections from blocking other requests."""

    daemon_threads = True


class ReviewRequestHandler(WSGIRequestHandler):
    timeout = 15


@dataclass
class ReviewRun:
    run_id: str
    algorithm: str
    experiment: str
    source_sha256: str
    summary: dict
    clusters: dict[int, dict]
    destination: Path

    @property
    def key(self) -> str:
        return f"{self.algorithm}/{self.experiment}"

    def state(self) -> dict[str, dict]:
        path = self.destination / "aspects.json"
        if not path.exists():
            return {}
        saved = json.loads(path.read_bytes())
        if saved["clusters_sha256"] != self.source_sha256:
            raise ReviewConflict("Состав кластеров изменился. Откройте актуальный прогон.")
        return saved["decisions"]

    def list_clusters(self, decisions: dict[str, dict]) -> list[dict]:
        return [{
            **cluster,
            **decisions.get(str(cluster["cluster_id"]), {
                "status": "pending", "accepted_name": None, "checked": "no", "revision": 0,
            }),
        } for cluster in self.clusters.values()]

    def save(self, payload: dict) -> dict:
        cluster_id = payload.get("cluster_id")
        expected_revision = payload.get("revision")
        status = payload.get("status")
        if type(cluster_id) is not int or cluster_id not in self.clusters:
            raise ValueError("Кластер отсутствует в этом прогоне.")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("Некорректная версия решения.")
        if not isinstance(status, str) or status not in STATES:
            raise ValueError("Выберите допустимое решение.")
        name = None
        if status == "accepted":
            value = payload.get("accepted_name")
            if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120 or not value.isprintable():
                raise ValueError("Введите название длиной до 120 символов.")
            name = value.strip()
        key = str(cluster_id)
        with locked(self.destination):
            decisions = self.state()
            revision = decisions.get(key, {}).get("revision", 0)
            if revision != expected_revision:
                raise ReviewConflict("Решение уже обновлено. Загрузите текущую версию.")
            decision = {
                "cluster_id": cluster_id, "status": status, "accepted_name": name,
                "checked": "no" if status == "pending" else "yes",
                "revision": revision + 1, "updated_at": datetime.now(UTC).isoformat(),
            }
            decisions[key] = decision
            write_bytes(self.destination / "aspects.json", json_bytes({
                "stage": "P1-10", "run_id": self.run_id, "algorithm": self.algorithm,
                "experiment": self.experiment, "clusters_sha256": self.source_sha256,
                "decisions": decisions,
            }))
        return decision

    def export(self) -> bytes:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(("algorithm", "experiment", "cluster_id", "size", "accepted_name", "checked", "status"))
        for cluster in self.list_clusters(self.state()):
            name = cluster["accepted_name"] or ""
            if name.startswith(("=", "+", "-", "@")):
                name = "'" + name
            writer.writerow((self.algorithm, self.experiment, cluster["cluster_id"], cluster["size"],
                             name, cluster["checked"], cluster["status"]))
        return stream.getvalue().encode("utf-8-sig")


def load_review_runs(results_dir: Path, run_id: str, *, required: bool = True) -> dict[str, ReviewRun]:
    run_id = validate_id(run_id)
    runs = {}
    for algorithm in ALGORITHMS:
        source_dir = results_dir / "cluster" / run_id / algorithm
        for source in sorted(source_dir.glob("*/summary.json"), reverse=True):
            cluster_file = source.with_name("clusters.jsonl")
            if not cluster_file.is_file():
                continue
            experiment = validate_id(source.parent.name)
            summary = json.loads(source.read_bytes())
            if summary.get("stage") != "P1-09" or summary["algorithm"] != algorithm or summary["run_id"] != run_id:
                raise ValueError(f"invalid P1-09 run metadata: {source}")
            body = cluster_file.read_bytes()
            rows = read_jsonl(cluster_file, content=body)
            clusters = {row["cluster_id"]: row for row in rows if row["cluster_id"] >= 0 and not row["is_noise"]}
            if len(clusters) != summary["clusters"] or sum(row["size"] for row in rows) != summary["segments"]:
                raise ValueError(f"inconsistent cluster counts: {cluster_file}")
            run = ReviewRun(run_id, algorithm, experiment, sha256(body).hexdigest(),
                            summary, clusters, results_dir / "aspects" / run_id / algorithm / experiment)
            runs[run.key] = run
    if not runs and required:
        raise ValueError(f"для корпуса {run_id} не найдены результаты P1-09")
    return runs


def review_app(runs: dict[str, ReviewRun]):
    asset_root = Path(__file__).with_name("review_web")
    assets = {url: (kind, (asset_root / filename).read_bytes()) for url, (filename, kind) in ASSETS.items()}
    token = token_urlsafe(24)

    def app(environ, start_response):
        def reply(status: str, kind: str, body: bytes, headers: list[tuple[str, str]] | None = None):
            start_response(status, [
                ("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"),
                *(headers or []),
            ])
            return [body]

        def json_reply(status: str, body: dict):
            return reply(status, "application/json; charset=utf-8", json_bytes(body))

        if environ.get("HTTP_HOST", "").split(":")[0] not in {"127.0.0.1", "localhost"}:
            return json_reply("403 Forbidden", {"error": "Интерфейс доступен с локального адреса."})
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        if method == "GET" and path in assets:
            return reply("200 OK", *assets[path])
        if method == "GET" and path == "/api/runs":
            return json_reply("200 OK", {
                "token": token,
                "runs": [{
                    "key": run.key, "algorithm": run.algorithm, "experiment": run.experiment, "run_id": run.run_id,
                    "created_at": run.summary["created_at"],
                } for run in runs.values()],
            })
        prefix = "/api/runs/"
        if not path.startswith(prefix):
            return json_reply("404 Not Found", {"error": "Страница не найдена."})
        algorithm, separator, remainder = path.removeprefix(prefix).partition("/")
        experiment, _, action = remainder.partition("/")
        run = runs.get(f"{algorithm}/{experiment}") if separator else None
        if run is None:
            return json_reply("404 Not Found", {"error": "Прогон не найден."})

        try:
            if method == "GET" and not action:
                return json_reply("200 OK", {
                    "segments": run.summary["segments"], "noise_count": run.summary["noise_count"],
                    "noise_fraction": run.summary["noise_fraction"], "clusters": run.list_clusters(run.state()),
                })
            if method == "GET" and action == "export.csv":
                return reply("200 OK", "text/csv; charset=utf-8", run.export(), [
                    ("Content-Disposition", f'attachment; filename="aspects-{run.algorithm}-{run.experiment}.csv"'),
                ])
            if method == "POST" and action == "decisions":
                if not compare_digest(environ.get("HTTP_X_REVIEW_TOKEN", "").encode(), token.encode()):
                    return json_reply("403 Forbidden", {"error": "Обновите страницу для сохранения решения."})
                size = int(environ.get("CONTENT_LENGTH") or "0")
                if not 0 < size <= 4096 or environ.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
                    return json_reply("400 Bad Request", {"error": "Некорректный запрос."})
                payload = json.loads(environ["wsgi.input"].read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Некорректное решение.")
                return json_reply("200 OK", run.save(payload))
        except (ReviewConflict, CollectionError) as error:
            return json_reply("409 Conflict", {"error": str(error)})
        except ValueError as error:
            return json_reply("400 Bad Request", {"error": str(error)})
        except OSError:
            LOGGER.exception("Aspect review I/O failed for %s", run.key)
            return json_reply("500 Internal Server Error", {"error": "Не удалось записать или прочитать решение."})
        return json_reply("404 Not Found", {"error": "Страница не найдена."})

    return app


def serve_review(config: ExperimentConfig, *, run_id: str, port: int) -> None:
    runs = load_review_runs(config.results_dir, run_id)
    with make_server("127.0.0.1", port, review_app(runs), ReviewServer, ReviewRequestHandler) as server:
        LOGGER.info("P1-10: %d прогона, http://127.0.0.1:%d", len(runs), server.server_port)
        server.serve_forever()
