"""Atomic remote artifact downloader for cloud deployments (Railway, Docker, HF Spaces)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import httpx


def download_if_missing(url: str | None, dest: Path, timeout: float = 180.0) -> tuple[bool, str | None]:
    """Stream-download a remote artifact atomically if missing or empty."""
    if dest.exists() and dest.stat().st_size > 0:
        return True, None
    clean_url = (url or "").strip()
    if not clean_url:
        return False, None

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with httpx.stream("GET", clean_url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            return False, f"Downloaded empty file from {clean_url}"
        tmp.replace(dest)
        return True, None
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return False, str(exc)


class ArtifactDownloader:
    """Manages non-blocking startup and on-demand downloads of model/BM25 artifacts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status: str = "idle"  # "idle" | "downloading" | "ready" | "error"
        self.error: str | None = None
        self._thread: threading.Thread | None = None

    def start_background(
        self,
        model_url: str | None,
        model_dest: Path,
        bm25_url: str | None,
        bm25_dest: Path,
        on_complete: Callable[[], None] | None = None,
    ) -> bool:
        need_model = bool((model_url or "").strip()) and not (model_dest.exists() and model_dest.stat().st_size > 0)
        need_bm25 = bool((bm25_url or "").strip()) and not (bm25_dest.exists() and bm25_dest.stat().st_size > 0)
        if not need_model and not need_bm25:
            return False

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self.status = "downloading"
            self.error = None

            def _worker() -> None:
                errors: list[str] = []
                if need_model:
                    _, err = download_if_missing(model_url, model_dest)
                    if err:
                        errors.append(f"model: {err}")
                if need_bm25:
                    _, err = download_if_missing(bm25_url, bm25_dest)
                    if err:
                        errors.append(f"bm25: {err}")
                if on_complete is not None:
                    try:
                        on_complete()
                    except Exception as exc:
                        errors.append(str(exc))
                with self._lock:
                    if errors:
                        self.status = "error"
                        self.error = "; ".join(errors)
                    else:
                        self.status = "ready"
                        self.error = None

            self._thread = threading.Thread(target=_worker, name="artifact-downloader", daemon=True)
            self._thread.start()
            return True
