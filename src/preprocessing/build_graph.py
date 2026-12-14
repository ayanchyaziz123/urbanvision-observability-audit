"""Neighbourhood graph of residential NTAs (Phase 3).

Queen contiguity on 2020 NTA polygons, computed on polygons buffered by
``--snap-m`` metres so that NTAs separated only by a street centreline gap or a
narrow excluded strip still touch. NTAs left isolated (islands, or residential
NTAs ringed by parks) are linked to their ``--k-isolated`` nearest neighbours
by centroid distance, and every such edge is flagged ``kind = knn``. Edges are
undirected and listed once in each direction.

    python -m src.preprocessing.build_graph [--snap-m 50] [--k-isolated 2]
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.preprocessing.build_panel import residential_ntas
from src.utils.config import base_parser, config_from_args, get_path
from src.utils.ledger import write_json
from src.utils.logging_utils import setup_logging


def contiguity_edges(geo: gpd.GeoDataFrame, snap_m: float, k_isolated: int) -> pd.DataFrame:
    g = geo.reset_index(drop=True)
    buf = gpd.GeoDataFrame(g[["nta_code"]], geometry=g.geometry.buffer(snap_m / 2), crs=g.crs)
    j = gpd.sjoin(buf, buf, predicate="intersects")
    j = j[j["nta_code_left"] != j["nta_code_right"]]
    e = pd.DataFrame({"src": j["nta_code_left"].values, "dst": j["nta_code_right"].values, "kind": "queen"})
    isolated = sorted(set(g["nta_code"]) - set(e["src"]))
    if isolated and k_isolated > 0:
        c = g.set_index("nta_code").geometry.centroid
        xy = np.c_[c.x, c.y]
        codes = c.index.to_numpy()
        extra = []
        for code in isolated:
            d = np.hypot(*(xy - xy[codes == code][0]).T)
            for nb in codes[np.argsort(d)[1:k_isolated + 1]]:
                extra += [(code, nb, "knn"), (nb, code, "knn")]
        e = pd.concat([e, pd.DataFrame(extra, columns=["src", "dst", "kind"])])
    e = e.drop_duplicates(["src", "dst"]).sort_values(["src", "dst"]).reset_index(drop=True)
    return e, isolated


def main(argv: list[str] | None = None) -> Path:
    ap = base_parser(__doc__)
    ap.add_argument("--snap-m", type=float, default=50.0)
    ap.add_argument("--k-isolated", type=int, default=2)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    log = setup_logging("build_graph", get_path(cfg, "logs"), args.log_level)
    res = residential_ntas(cfg)
    geo = gpd.read_file(get_path(cfg, "boundaries") / "nta2020.geojson").rename(columns={"nta2020": "nta_code"})
    geo = geo[geo["nta_code"].isin(res["nta_code"])][["nta_code", "geometry"]].to_crs(cfg["study_area"]["metric_crs"])
    e, isolated = contiguity_edges(geo, args.snap_m, args.k_isolated)
    out = get_path(cfg, "processed") / "nta_graph_edges.csv"
    e.to_csv(out, index=False)
    deg = e.groupby("src").size().reindex(geo["nta_code"], fill_value=0)
    import networkx as nx  # noqa: PLC0415
    G = nx.from_pandas_edgelist(e, "src", "dst")
    G.add_nodes_from(geo["nta_code"])
    summary = {"nodes": int(len(geo)), "undirected_edges": int(len(e) // 2), "snap_m": args.snap_m,
               "isolated_before_knn": isolated, "knn_edges_undirected": int((e["kind"] == "knn").sum() // 2),
               "degree_min": int(deg.min()), "degree_median": float(deg.median()), "degree_max": int(deg.max()),
               "connected_components": nx.number_connected_components(G)}
    write_json(get_path(cfg, "metadata") / "graph_summary.json", summary)
    log.info("graph: %s -> %s", summary, out)
    return out


if __name__ == "__main__":
    main()
