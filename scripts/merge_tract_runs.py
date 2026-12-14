"""Merge the two parallel tract_framework runs (--tag _a, --tag _b) into
results/tract_audit/{metrics,indicators}.csv. Indicators are recomputed from the merged
metrics with reliability from reliability.json (finite-psi version)."""
import json
from pathlib import Path

import pandas as pd

from src.experiments.tract_framework import indicators

D = Path(__file__).resolve().parents[1] / "results" / "tract_audit"
M = pd.concat([pd.read_csv(D / "metrics_a.csv"), pd.read_csv(D / "metrics_b.csv")], ignore_index=True)
rel = json.loads((D / "reliability.json").read_text())
M.to_csv(D / "metrics.csv", index=False)
indicators(M, rel).to_csv(D / "indicators.csv", index=False)
print("merged", len(M), "metric rows")
