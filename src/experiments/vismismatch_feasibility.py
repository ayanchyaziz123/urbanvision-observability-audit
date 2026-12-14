"""VisMismatch feasibility: do visually similar NTAs differ in rent burden more or less
than chance, geography and survey noise would imply?

Descriptive (no prediction): embeddings are centred per NAIP year over all NTAs (no
labels involved), standardised per dimension, and compared by cosine similarity.
Pairs are unordered NTA pairs within one vintage t in {2017, 2019, 2021, 2022}.

Pair sets per vintage:
  visual   each NTA's 5 most visually similar NTAs
  geo      each NTA's 5 geographically nearest NTAs (centroid distance)
  random   all pairs
  dmatch   for every visual pair, a random pair with nearly the same distance (+-10%)
Survey noise: z = |y_i - y_j| / sqrt(psi_i + psi_j), psi = (MOE/1.645)^2; p two-sided;
Benjamini-Hochberg over all pairs of a set and year.

Outputs: results/vismismatch/{pair_sets.csv, top_pairs.csv, feasibility.json}

    python -m src.experiments.vismismatch_feasibility
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.experiments.common import load
from src.utils.config import get_path, load_config

K = 5
NONCIRC = ["unemployment_rate", "renter_share", "transit_commute_rate",
           "renter_severe_crowding_rate", "vacancy_rate"]
QUASI = ["log_renter_median_income"]          # mechanically tied to burden: reported separately


def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def emb_year(D, t):
    m = (D.d.vintage == t).to_numpy()
    X = D.img[m] - D.img[m].mean(0)
    X = X / D.img.std(0)                       # global per-dimension scale
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return m, X


def pairs_from(idx_lists):
    s = {tuple(sorted((i, j))) for i, js in enumerate(idx_lists) for j in js}
    return np.array(sorted(s))


def main():
    cfg = load_config(None)
    D = load(cfg=cfg)
    p = pd.read_csv(get_path(cfg, "processed") / "nta_acs_panel.csv")
    names = p.drop_duplicates("nta_code").set_index("nta_code").nta_name
    out = get_path(cfg, "processed").parents[1] / "results" / "vismismatch"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, top, summ = [], [], {}

    for t in sorted(D.d.vintage.unique()):
        m, X = emb_year(D, t)
        g = D.d[m].reset_index(drop=True)
        C = D.census[m].reset_index(drop=True)
        n = len(g)
        S = X @ X.T
        xy = g[["x", "y_coord"]].to_numpy()
        dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        y, psi = g.y.to_numpy(), g.psi.to_numpy()
        iu = np.triu_indices(n, 1)

        S_ = S.copy(); np.fill_diagonal(S_, -np.inf)
        d_ = dist.copy(); np.fill_diagonal(d_, np.inf)
        sets = {"visual": pairs_from(np.argsort(-S_, 1)[:, :K]),
                "geo": pairs_from(np.argsort(d_, 1)[:, :K]),
                "random": np.c_[iu]}
        # distance-matched controls for visual pairs
        allp, alld = np.c_[iu], dist[iu]
        ctrl = []
        for i, j in sets["visual"]:
            cand = np.where(np.abs(alld - dist[i, j]) <= 0.1 * dist[i, j] + 0.2)[0]
            ctrl.append(allp[rng.choice(cand)])
        sets["dmatch"] = np.array(ctrl)
        # visual pairs in different boroughs, far apart (> 5 km)
        v = sets["visual"]
        sets["visual_far_xboro"] = v[(dist[v[:, 0], v[:, 1]] > 5) & (g.borough.to_numpy()[v[:, 0]] != g.borough.to_numpy()[v[:, 1]])]

        for name, P in sets.items():
            i, j = P[:, 0], P[:, 1]
            dy = np.abs(y[i] - y[j]); se = np.sqrt(psi[i] + psi[j]); z = dy / se
            pv = 2 * stats.norm.sf(z)
            rows.append({"vintage": int(t), "set": name, "n_pairs": len(P),
                         "mean_sim": float(S[i, j].mean()), "median_km": float(np.median(dist[i, j])),
                         "same_borough": float((g.borough.to_numpy()[i] == g.borough.to_numpy()[j]).mean()),
                         "mean_abs_dy": float(dy.mean()), "median_abs_dy": float(np.median(dy)),
                         "frac_sig_raw": float((pv < .05).mean()), "frac_sig_bh": float((bh(pv) < .05).mean())})

        # all-pairs association, controlling distance and borough; NTA bootstrap CI
        ally = np.abs(y[iu[0]] - y[iu[1]])
        sb = (g.borough.to_numpy()[iu[0]] == g.borough.to_numpy()[iu[1]]).astype(float)
        Xr = np.c_[np.ones(len(ally)), S[iu], np.log1p(dist[iu]), sb]
        Xr[:, 1:] = (Xr[:, 1:] - Xr[:, 1:].mean(0)) / Xr[:, 1:].std(0)
        beta = np.linalg.lstsq(Xr, ally, rcond=None)[0]
        boots = []
        for _ in range(300):
            keep = np.zeros(n, bool); keep[rng.choice(n, n)] = True     # node bootstrap (subset)
            sel = keep[iu[0]] & keep[iu[1]]
            boots.append(np.linalg.lstsq(Xr[sel], ally[sel], rcond=None)[0][1])
        summ[int(t)] = {"corr_sim_dist": float(np.corrcoef(S[iu], dist[iu])[0, 1]),
                        "beta_sim_on_absdy_per_sd": float(beta[1]),
                        "beta_ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                        "sd_absdy": float(ally.std())}

        # VSMI variants on visual pairs
        i, j = sets["visual"][:, 0], sets["visual"][:, 1]
        dy = np.abs(y[i] - y[j]); se = np.sqrt(psi[i] + psi[j])
        pv = 2 * stats.norm.sf(dy / se); q = bh(pv)
        v0 = S[i, j] * dy
        v1 = S[i, j] * np.maximum(dy - 1.96 * se, 0)
        for k in range(len(i)):
            a, b = (i[k], j[k]) if y[i[k]] >= y[j[k]] else (j[k], i[k])
            top.append({"vintage": int(t), "hi": g.nta_code[a], "hi_name": names.get(g.nta_code[a]),
                        "lo": g.nta_code[b], "lo_name": names.get(g.nta_code[b]),
                        "boro_hi": g.borough[a], "boro_lo": g.borough[b],
                        "cos": S[a, b], "km": dist[a, b], "y_hi": y[a], "y_lo": y[b],
                        "se_diff": se[k], "z": dy[k] / se[k], "q_bh": q[k], "vsmi0": v0[k], "vsmi1": v1[k],
                        **{f"d_{c}": (C[c][a] - C[c][b]) / D.census[c].std() for c in NONCIRC + QUASI}})

    P = pd.DataFrame(rows); T = pd.DataFrame(top)
    P.to_csv(out / "pair_sets.csv", index=False); T.to_csv(out / "top_pairs.csv", index=False)

    # NTA-level mismatch score and its relation to target extremity and persistence
    T2 = pd.concat([T.rename(columns={"hi": "nta"}), T.rename(columns={"lo": "nta"})])
    ms = T2.groupby(["nta", "vintage"]).z.mean().unstack()
    ext = D.d.assign(ext=lambda x: (x.y - x.groupby("vintage").y.transform("median")).abs()).pivot(
        index="nta_code", columns="vintage", values="ext")
    pers = {"corr_mismatch_2017_vs_2022": float(ms[2017].corr(ms[2022], method="spearman")),
            "corr_mismatch_vs_extremity_2022": float(ms[2022].corr(ext.loc[ms.index, 2022], method="spearman"))}

    # explainability among significant visual pairs (hi-burden minus lo-burden, SD units)
    sig = T[T.q_bh < .05]
    expl = {c: {"mean_diff_sd": float(sig[f"d_{c}"].mean()),
                "frac_positive": float((sig[f"d_{c}"] > 0).mean()),
                "sign_test_p": float(stats.binomtest(int((sig[f"d_{c}"] > 0).sum()), len(sig)).pvalue)}
            for c in NONCIRC + QUASI}

    # CV check: does an NTA retrieve itself across flights (2019 -> 2021)?
    ret = {}
    for a, b in [(2017, 2019), (2019, 2021), (2021, 2022)]:
        ma, Xa = emb_year(D, a); mb, Xb = emb_year(D, b)
        na, nb = D.d.nta_code[ma].to_numpy(), D.d.nta_code[mb].to_numpy()
        common = np.intersect1d(na, nb)
        ia = [np.where(na == c)[0][0] for c in common]; ib = [np.where(nb == c)[0][0] for c in common]
        Sab = Xa[ia] @ Xb[ib].T
        rank = (Sab > np.diag(Sab)[:, None]).sum(1)
        ret[f"{a}->{b}"] = {"top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()),
                            "n": len(common)}

    res = {"pair_sets_mean_over_years": P.groupby("set")[["n_pairs", "mean_sim", "median_km", "same_borough",
                                                          "mean_abs_dy", "frac_sig_raw", "frac_sig_bh"]].mean().round(4).to_dict("index"),
           "association_all_pairs": summ, "nta_mismatch": pers,
           "explain_sig_visual_pairs": {"n_sig_pairs": len(sig), "by_covariate": expl},
           "cross_year_self_retrieval": ret}
    (out / "feasibility.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    cols = ["vintage", "hi_name", "boro_hi", "y_hi", "lo_name", "boro_lo", "y_lo", "cos", "km", "z", "q_bh", "vsmi1"]
    print(T.sort_values("vsmi1", ascending=False).drop_duplicates(["hi", "lo"])[cols].head(12).round(3).to_string(index=False))
    print(T[(T.km > 5) & (T.boro_hi != T.boro_lo)].sort_values("vsmi1", ascending=False)[cols].head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
