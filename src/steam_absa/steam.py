"""Public Steam Store catalog and review requests."""

import http.client
import json
import logging
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)
SEARCH_URL = "https://store.steampowered.com/search/results/"
DETAILS_URL = "https://store.steampowered.com/api/appdetails"
REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
PAGE_SIZE = 100


class CollectionError(Exception):
    """The corpus cannot be completed with the available inputs."""


def retry_after(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        until = parsedate_to_datetime(value)
    except (ValueError, OverflowError):
        return 0
    if until.tzinfo is None:
        until = until.replace(tzinfo=UTC)
    return max(0, (until - datetime.now(UTC)).total_seconds())


class SteamClient:
    def __init__(self, delay: float):
        self.delay = delay
        self.last_request: float | None = None

    def get(self, endpoint: str, params: dict) -> bytes:
        request = Request(f"{endpoint}?{urlencode(params)}", headers={"User-Agent": "steam-absa/0.1"})
        wait = 0.0
        for backoff in (2, 4, 8, None):
            if self.last_request is not None:
                wait = max(wait, self.delay - (time.monotonic() - self.last_request))
            if wait > 0:
                time.sleep(wait)
            server_delay = 0.0
            try:
                self.last_request = time.monotonic()
                with urlopen(request, timeout=30) as response:
                    return response.read()
            except HTTPError as error:
                status = error.code
                server_delay = retry_after(error.headers.get("Retry-After"))
                error.close()
                reason = f"HTTP {status}"
                if status != 429 and not 500 <= status < 600:
                    raise CollectionError(f"{endpoint}: {reason}") from error
            except (URLError, OSError, http.client.HTTPException) as error:
                reason = str(error)
            if backoff is None:
                raise CollectionError(f"{endpoint}: exhausted retries ({reason})")
            wait = max(backoff, server_delay)
            LOGGER.warning("%s: %s, retry in %.1fs", endpoint, reason, wait)
        raise AssertionError("retry loop has no terminal attempt")


class SearchRows(HTMLParser):
    def __init__(self, html: str):
        super().__init__()
        self.rows: list[dict] = []
        self.row: dict | None = None
        self.read_title = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "a" and "search_result_row" in classes:
            href = attributes.get("href") or ""
            path = urlsplit(href).path.split("/")
            app_id = attributes.get("data-ds-appid") or ""
            single_app = (
                len(path) >= 3 and path[1:3] == ["app", app_id]
                and app_id.isascii() and app_id.isdecimal() and int(app_id) > 0
            )
            self.row = {
                "app_id": int(app_id) if single_app else None,
                "title": "",
                "store_path": urlsplit(href).path,
            }
            self.rows.append(self.row)
        elif self.row is not None and tag == "span" and "title" in classes:
            self.read_title = True

    def handle_data(self, data: str) -> None:
        if self.read_title and self.row is not None:
            self.row["title"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag in ("span", "a"):
            self.read_title = False
        if tag == "a":
            self.row = None


def search_page(payload: dict, offset: int) -> tuple[list[dict], int]:
    html = payload.get("results_html")
    total = payload.get("total_count")
    if (
        payload.get("success") not in (True, 1)
        or payload.get("start") != offset
        or not isinstance(html, str)
        or type(total) is not int or total < 0
    ):
        raise CollectionError(f"unexpected Steam search response at offset {offset}")
    rows = SearchRows(html).rows
    if len(rows) > PAGE_SIZE or (len(rows) < PAGE_SIZE and offset + len(rows) < total):
        raise CollectionError(f"incomplete Steam search page at offset {offset}")
    for row in rows:
        row["title"] = row["title"].strip() or None
    return rows, total


def app_details(payload: dict, app_id: int) -> dict:
    item = payload.get(str(app_id))
    if not isinstance(item, dict):
        raise CollectionError(f"unexpected Steam app details for {app_id}")
    if item.get("success") is False:
        return {"eligible": False, "reason": "app_details_unavailable"}
    data = item.get("data")
    if item.get("success") is not True or not isinstance(data, dict):
        raise CollectionError(f"incomplete Steam app details for {app_id}")
    product_type = data.get("type")
    release = data.get("release_date")
    if not isinstance(product_type, str):
        raise CollectionError(f"missing Steam product type for {app_id}")
    if product_type != "game":
        return {"eligible": False, "reason": "not_a_game", "type": product_type}
    if not isinstance(release, dict) or type(release.get("coming_soon")) is not bool:
        raise CollectionError(f"missing Steam release status for {app_id}")
    released = not release["coming_soon"]
    return {
        "eligible": released,
        "reason": "released_game" if released else "coming_soon",
        "type": product_type,
        "release_date": release.get("date"),
        "title": data.get("name"),
    }


def review_page(payload: dict, seen_cursors: set[str]) -> tuple[list, str | None, dict]:
    response = payload.get("response")
    if not isinstance(response, dict):
        raise CollectionError("missing Steam review response")
    summary = response.get("query_summary") or {}
    if not isinstance(summary, dict):
        raise CollectionError("invalid Steam review summary")
    reviews = response.get("reviews")
    if reviews is None and (summary.get("num_reviews") == 0 or response.get("total_matching") == 0):
        reviews = []
    if not isinstance(reviews, list):
        raise CollectionError("missing or invalid Steam reviews list")
    if "num_reviews" in summary and (
        type(summary["num_reviews"]) is not int or summary["num_reviews"] != len(reviews)
    ):
        raise CollectionError("Steam review page count differs from the records returned")
    if not reviews:
        return reviews, None, summary
    cursor = response.get("cursor")
    if not isinstance(cursor, str) or not cursor.strip() or cursor in seen_cursors:
        raise CollectionError("missing or repeated cursor on a non-empty Steam review page")
    return reviews, cursor, summary


def review_params(app_id: int, language: str, cursor: str, count: int) -> dict:
    return {"input_json": json.dumps({
        "appid": app_id, "filter": 1, "languages": [language], "cursor": cursor,
        "review_type": 0, "purchase_type": 1, "num_per_page": count,
        "filter_offtopic_activity": True,
    }, separators=(",", ":"))}
