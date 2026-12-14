"""Configuration loading, path resolution and shared CLI arguments."""
from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _apply_override(cfg: dict, assignment: str) -> None:
    """Apply a ``section.key=value`` override; the value is parsed as YAML."""
    if "=" not in assignment:
        raise ValueError(f"Override must look like key.sub=value, got {assignment!r}")
    dotted, raw = assignment.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set {dotted}: {k} is not a mapping")
    node[keys[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> dict:
    """Load the default config, merge ``path`` on top of it, then apply overrides."""
    with open(DEFAULT_CONFIG) as fh:
        cfg = yaml.safe_load(fh) or {}
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path) as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    for assignment in overrides or []:
        _apply_override(cfg, assignment)
    return cfg


def resolve_path(p: str | Path) -> Path:
    """Resolve a config path: ``~`` is expanded, relative paths are repo-relative."""
    path = Path(os.path.expanduser(str(p)))
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_path(cfg: dict, key: str) -> Path:
    """Return ``cfg['paths'][key]`` as an absolute path and make sure it exists."""
    path = resolve_path(cfg["paths"][key])
    path.mkdir(parents=True, exist_ok=True)
    return path


def study_counties(cfg: dict) -> dict[str, str]:
    """County FIPS -> borough for the configured study area."""
    counties = dict(cfg["study_area"]["counties"])
    if not cfg["study_area"].get("include_staten_island", False):
        counties.pop("085", None)
    return counties


def year_range(pair: list[int] | tuple[int, int]) -> list[int]:
    start, end = int(pair[0]), int(pair[1])
    return list(range(start, end + 1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config file")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Override a config value, e.g. --set time.imagery_years=[2019,2020]",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def config_from_args(args: argparse.Namespace) -> dict:
    return load_config(args.config, args.overrides)
