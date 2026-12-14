"""HTTP helpers: retries with exponential backoff, resumable downloads, disk guard."""
from __future__ import annotations

import hashlib
import logging
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import requests

log = logging.getLogger(__name__)
T = TypeVar("T")

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
_SECRET_PARAMS = ("key", "access_token", "token", "api_key")


def redact(url: str | None) -> str:
    """Remove credential query parameters from a URL before it is logged."""
    if not url:
        return str(url)
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    parts = urlsplit(url)
    query = [(k, "REDACTED" if k.lower() in _SECRET_PARAMS else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit(parts._replace(query=urlencode(query)))


class DownloadError(RuntimeError):
    """Raised when a download keeps failing after all retries."""


class InsufficientDiskSpace(RuntimeError):
    pass


def make_session(user_agent: str = "UrbanVision-research-pipeline/0.1") -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    return session


def check_disk_space(path: Path, min_free_gb: float | None, needed_bytes: int = 0) -> None:
    if not min_free_gb:
        return
    probe = path if path.exists() else next((p for p in path.parents if p.exists()), Path("/"))
    free = shutil.disk_usage(probe).free
    if free - needed_bytes < min_free_gb * 1024**3:
        raise InsufficientDiskSpace(
            f"Only {free / 1024**3:.2f} GiB free at {probe}; refusing to continue "
            f"(download.min_free_gb={min_free_gb}). Free space or lower the threshold."
        )


def _sleep_backoff(attempt: int, base: float, retry_after: str | None = None) -> None:
    if retry_after and retry_after.isdigit():
        delay = float(retry_after)
    else:
        delay = base * (2 ** (attempt - 1)) + random.uniform(0, base)
    time.sleep(min(delay, 300.0))


def retry_call(
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    backoff: float = 2.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    description: str = "call",
) -> T:
    """Call ``fn`` until it succeeds or ``max_attempts`` is exhausted."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            if attempt == max_attempts:
                raise
            log.warning("%s failed (attempt %d/%d): %s", description, attempt, max_attempts, exc)
            _sleep_backoff(attempt, backoff)
    raise AssertionError("unreachable")


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    session: requests.Session | None = None,
    max_attempts: int = 5,
    backoff: float = 2.0,
    timeout: tuple[float, float] = (15, 180),
    data: dict[str, Any] | None = None,
) -> Any:
    """GET (or POST, when ``data`` is given) a JSON document, retrying on
    network errors and retryable status codes."""
    session = session or make_session()
    for attempt in range(1, max_attempts + 1):
        try:
            if data is not None:
                resp = session.post(url, params=params, data=data, timeout=timeout, allow_redirects=False)
            else:
                resp = session.get(url, params=params, timeout=timeout, allow_redirects=False)
            if resp.status_code in RETRYABLE_STATUS:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            if 300 <= resp.status_code < 400:
                # e.g. Census API redirects to missing_key.html instead of returning 401.
                raise DownloadError(f"Redirected to {redact(resp.headers.get('location'))} for {redact(resp.url)}")
            resp.raise_for_status()
            return resp.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status not in RETRYABLE_STATUS:
                raise DownloadError(f"{redact(url)}: HTTP {status}: {exc.response.text[:300]}") from exc
            if attempt == max_attempts:
                raise DownloadError(f"{redact(url)}: giving up after {max_attempts} attempts: {type(exc).__name__}") from exc
            retry_after = exc.response.headers.get("Retry-After") if getattr(exc, "response", None) is not None else None
            log.warning("GET %s failed (attempt %d/%d): %s", redact(url), attempt, max_attempts, type(exc).__name__)
            _sleep_backoff(attempt, backoff, retry_after)
    raise AssertionError("unreachable")


def download_file(
    url: str,
    dest: str | Path,
    *,
    params: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    overwrite: bool = False,
    resume: bool = True,
    max_attempts: int = 5,
    backoff: float = 2.0,
    timeout: tuple[float, float] = (15, 180),
    chunk_bytes: int = 1 << 20,
    min_free_gb: float | None = None,
    min_bytes: int = 1,
) -> Path:
    """Download ``url`` to ``dest`` atomically, resuming partial ``.part`` files.

    If the server honours HTTP Range requests, an interrupted download resumes
    where it stopped; otherwise it restarts. The final file only appears once
    the transfer is complete.
    """
    dest = Path(dest)
    if dest.exists() and not overwrite:
        log.debug("exists, skipping: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if not resume and part.exists():
        part.unlink()
    session = session or make_session()

    for attempt in range(1, max_attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(url, params=params, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416:  # range not satisfiable: the .part is already complete or stale
                    part.unlink(missing_ok=True)
                    raise requests.HTTPError("HTTP 416, restarting", response=resp)
                if resp.status_code in RETRYABLE_STATUS:
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                append = offset > 0 and resp.status_code == 206
                if offset and not append:
                    log.info("server ignored Range header; restarting %s", dest.name)
                length = resp.headers.get("Content-Length")
                check_disk_space(dest.parent, min_free_gb, int(length) if length and length.isdigit() else 0)
                with open(part, "ab" if append else "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_bytes):
                        if chunk:
                            fh.write(chunk)
            size = part.stat().st_size
            if size < min_bytes:
                raise DownloadError(f"{redact(url)}: downloaded only {size} bytes")
            part.replace(dest)
            return dest
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError,
                requests.exceptions.ChunkedEncodingError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status not in RETRYABLE_STATUS and status != 416:
                raise DownloadError(f"{redact(url)}: HTTP {status}") from exc
            if attempt == max_attempts:
                raise DownloadError(f"{redact(url)}: giving up after {max_attempts} attempts: {type(exc).__name__}") from exc
            log.warning("download %s failed (attempt %d/%d): %s", dest.name, attempt, max_attempts, type(exc).__name__)
            _sleep_backoff(attempt, backoff)
    raise AssertionError("unreachable")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def session_from_config(cfg: dict) -> requests.Session:
    return make_session(cfg["download"]["user_agent"])


def download_kwargs(cfg: dict) -> dict[str, Any]:
    d = cfg["download"]
    return {
        "max_attempts": d["max_attempts"],
        "backoff": d["backoff_seconds"],
        "timeout": (d["timeout_connect"], d["timeout_read"]),
        "chunk_bytes": d["chunk_bytes"],
        "min_free_gb": d["min_free_gb"],
    }
