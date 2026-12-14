"""Logging to console and to a per-step log file under data/metadata/logs."""
from __future__ import annotations

import logging
from pathlib import Path

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(name: str, log_dir: str | Path | None = None, level: str = "INFO") -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(level.upper())
    if not any(getattr(h, "_urbanvision_console", False) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FMT, "%H:%M:%S"))
        console._urbanvision_console = True  # type: ignore[attr-defined]
        root.addHandler(console)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (log_dir / f"{name}.log").resolve()
        if not any(getattr(h, "baseFilename", None) == str(log_file) for h in root.handlers):
            fh = logging.FileHandler(log_file)
            fh.setFormatter(logging.Formatter(_FMT))
            root.addHandler(fh)
    # Third-party libraries are noisy at INFO.
    for noisy in ("urllib3", "googleapiclient", "google", "fiona", "rasterio", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(name)
