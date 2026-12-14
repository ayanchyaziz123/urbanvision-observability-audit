"""Run every data-collection step, skipping (not failing) steps that lack credentials.

    python -m src.data_collection.run_all
    python -m src.data_collection.run_all --skip osm mapillary

Order: legacy import -> boundaries -> patch footprints -> ACS -> Zillow ->
evictions -> Sentinel-2 -> NAIP -> OSM -> Mapillary -> validation report.
"""
from __future__ import annotations

from src.utils.config import base_parser

STEPS = [
    ("legacy", "src.data_collection.import_legacy_panel", []),
    ("boundaries", "src.data_collection.download_boundaries", []),
    ("patches_naip", "src.preprocessing.image_patching", ["--source", "naip"]),
    ("patches_sentinel2", "src.preprocessing.image_patching", ["--source", "sentinel2"]),
    ("acs", "src.data_collection.download_acs", ["--verify-against-legacy"]),
    ("zillow", "src.data_collection.download_zillow", []),
    ("evictions", "src.data_collection.download_evictions", []),
    ("sentinel2", "src.data_collection.download_satellite", []),
    ("naip", "src.data_collection.download_naip", []),
    ("osm", "src.data_collection.download_osm", []),
    ("mapillary", "src.data_collection.download_mapillary", []),
    ("validate", "src.data_collection.validate_collection", []),
]


def main(argv: list[str] | None = None) -> None:
    import importlib
    import logging

    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--skip", nargs="*", default=[], choices=[s[0] for s in STEPS])
    parser.add_argument("--only", nargs="*", choices=[s[0] for s in STEPS])
    args = parser.parse_args(argv)
    common = ["--config", args.config, "--log-level", args.log_level]
    for o in args.overrides:
        common += ["--set", o]
    log = logging.getLogger("run_all")
    outcome = {}
    for name, module, extra in STEPS:
        if name in args.skip or (args.only and name not in args.only):
            continue
        try:
            importlib.import_module(module).main(common + extra)
            outcome[name] = "ok"
        except SystemExit as exc:  # collectors exit(2) when credentials are missing
            outcome[name] = "skipped (missing credentials)" if exc.code == 2 else f"exit {exc.code}"
        except Exception as exc:  # keep going so the validation report still gets written
            outcome[name] = f"error: {exc}"
            log.exception("step %s failed", name)
    print("\nCollection summary:")
    for k, v in outcome.items():
        print(f"  {k:<18} {v}")


if __name__ == "__main__":
    main()
