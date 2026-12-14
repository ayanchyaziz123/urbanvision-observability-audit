"""Integration test: legacy import -> validation report on a SYNTHETIC legacy folder.

Exercises the real CLI entry points end to end without network access.
"""
from __future__ import annotations

import json

import yaml

from src.data_collection import import_legacy_panel, validate_collection


def test_import_and_validate(tmp_path, synthetic_panel, cfg):
    legacy_dir = tmp_path / "legacy_src"
    legacy_dir.mkdir()
    synthetic_panel.to_csv(legacy_dir / "nta_panel_final.csv", index=False)
    cfg["legacy"]["source_dir"] = str(legacy_dir)
    cfg["legacy"]["files"] = ["nta_panel_final.csv", "absent.csv"]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    import_legacy_panel.main(["--config", str(cfg_path)])
    meta = tmp_path / "data" / "metadata"
    audit = json.loads((meta / "legacy_audit.json").read_text())
    assert audit["panel"]["all_zero_columns"] == ["eviction_count"]

    validate_collection.main(["--config", str(cfg_path)])
    md = (meta / "dataset_validation_report.md").read_text()
    assert "Persistence baseline" in md
    report = json.loads((meta / "dataset_validation_report.json").read_text())
    status = {s["source"]: s["status"] for s in report["sources"]}
    assert status["Legacy panel (published study)"] == "collected"
    assert status["Sentinel-2 L2A composites (GEE)"] == "blocked: credentials"
    assert report["temporal_overlap"]["imagery_source"].startswith("config")
