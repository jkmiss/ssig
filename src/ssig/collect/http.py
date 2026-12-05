"""Polite, cached HTTP for the collectors. Polite = rate-limited, with
backoff on errors and a User-Agent that says what this is, so platforms don't
think I'm a scraper.

Every response is written to disk (one JSON file per request) before it is
parsed as raw data, so a run can be repeated offline and every number in the
paper can be traced back to the exact bytes a platform returned. To force a
refetch, delete the cache folder (data/raw/<source>/).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Tells platform operators this is academic research on public data.
USER_AGENT = "ssig-research/0.1 (academic Internet-shutdown measurement study; public data only)"


class Fetcher:
    """One HTTP session for all collectors: cache, rate limit, retries.

    offline=True never touches the network and fails on anything not cached,
    which is how I check that a run is fully reproducible from the cache.
    """

    def __init__(self, cache_dir: str | Path = "data/raw", min_interval_s: float = 1.0, timeout_s: float = 90,
                 retries: int = 5, headers: dict | None = None, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.offline = offline
        self._last = 0.0
        self.session = requests.Session()
        # it will retry up to 5 times with increasing wait time, on 429 (too many
        # requests) and 5xx server errors, and obeys the server's Retry-After header
        retry = Retry(total=retries, backoff_factor=2.0, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        ua = USER_AGENT
        # in case an operator wants to contact me; off unless SSIG_CONTACT is set
        contact = os.environ.get("SSIG_CONTACT")
        if contact:
            ua += f" contact={contact}"
        self.session.headers.update({"User-Agent": ua, **(headers or {})})

    def _key(self, source: str, url: str, params: dict | None) -> Path:  # cache file name
        # same URL + params -> same hash -> same file; any changed param -> new file
        blob = json.dumps({"url": url, "params": params or {}}, sort_keys=True, default=str)
        h = hashlib.sha1(blob.encode()).hexdigest()[:20]
        return self.cache_dir / source / f"{h}.json"

    def _wait(self):  # this is effectively the rate limit
        dt = time.monotonic() - self._last
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)
        self._last = time.monotonic()

    def get(self, source: str, url: str, params: dict | None = None, as_json: bool = True,
            headers: dict | None = None, validate=None):
        """GET with cache. Cached reply -> return it. Otherwise wait, fetch,
        check, save, return.

        Some APIs answer 200 OK with an error inside the body (OONI does this).
        `validate(body)` returns an error message for those; they raise and are
        NOT cached, so a bad reply never ends up in the cache."""
        path = self._key(source, url, params)
        if path.exists():
            rec = json.loads(path.read_text())
            return rec["body"]
        if self.offline:
            raise FileNotFoundError(f"offline and not cached: {url} {params}")
        self._wait()
        r = self.session.get(url, params=params, timeout=self.timeout_s, headers=headers)
        if r.status_code >= 400:
            # keep the platform's own error text; a bare "400 Bad Request" tells me nothing
            raise requests.HTTPError(f"{r.status_code} for {r.url}: {r.text[:500]}", response=r)
        body = r.json() if as_json else r.text
        if validate is not None:
            err = validate(body)
            if err:
                raise RuntimeError(f"{source}: bad reply for {url} {params}: {err}")
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"url": url, "params": params, "fetched_at": datetime.now(timezone.utc).isoformat(),
               "status": r.status_code, "body": body}
        path.write_text(json.dumps(rec))
        return body
