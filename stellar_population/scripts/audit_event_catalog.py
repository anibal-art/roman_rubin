#!/usr/bin/env python3
"""Read-only audit of a materialized GBTDS event catalogue.

Independent of the builder (build_precomputed_event_catalogs.py): it
recomputes the microlensing quantities from the stored inputs and reports
the design choices that matter downstream.

(A) physics : thetaE, tE, piE, source radius, theta_star and rho
              recomputed from mass, D_L, D_S, mu_rel, logL, logTe;
(B) calendar: t0 range and events per year;
(C) kinematics: D_L, D_S, mu_rel tails and the effect of the GENULENS
              weight wtj (not applied in production) on tE;
(D) source photometry: colours vs T_eff (Spearman) and F146mag vs W149.

Usage:
    python stellar_population/scripts/audit_event_catalog.py CATALOG.parquet [--types FFP BH]
"""
import argparse

import numpy as np
import pandas as pd
from astropy.time import Time

KAPPA = 8.144            # mas / M_sun
M_JUP_IN_MSUN = 9.5458e-4
RSUN_IN_AU = 0.00465047  # theta*[mas] = R[Rsun] * RSUN_IN_AU / D_S[kpc]
TSUN = 5772.0

COLUMNS = [
    "system_type", "mass_planet", "mass_star", "D_L", "D_S", "mu_rel",
    "thetaE", "thetas", "radius", "rho", "tE", "piE", "logL", "logTe",
    "t0", "u0", "wtj_genulens", "gmag", "imag", "F087mag", "F213mag",
    "F146mag", "W149",
]


def pct(x, q=(0.1, 1, 50, 99, 99.9)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return "  ".join(f"p{p:g}={np.percentile(x, p):.4g}" for p in q)


def weighted_median(x, w):
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cw, 0.5 * cw[-1])])


def audit(d, label):
    print("=" * 78)
    print(f"{label}: {len(d)} events")
    print("=" * 78)

    # (A) physics ----------------------------------------------------------
    mass = np.where(
        d["mass_planet"] > 0,
        d["mass_planet"] * M_JUP_IN_MSUN,
        d["mass_star"],
    )
    dl, ds = d["D_L"] / 1e3, d["D_S"] / 1e3          # pc -> kpc
    pirel = 1.0 / dl - 1.0 / ds                       # mas
    thetae = np.sqrt(KAPPA * mass * pirel)            # mas
    radius = np.sqrt(10 ** d["logL"]) / (10 ** d["logTe"] / TSUN) ** 2
    thetas = radius * RSUN_IN_AU / ds                 # mas
    recomputed = {
        "thetaE": thetae,
        "tE": thetae / d["mu_rel"] * 365.25,
        "piE": pirel / thetae,
        "radius": radius,
        "thetas": thetas,
        "rho": thetas / thetae,
    }
    print("(A) max |recomputed/catalogue - 1| (Stefan-Boltzmann radius with T_sun=5772 K):")
    for key, value in recomputed.items():
        rel = np.abs(np.asarray(value) / d[key].to_numpy(float) - 1.0)
        print(f"    {key:7s} max={np.nanmax(rel):.2e}  p99={np.nanpercentile(rel, 99):.2e}")
    print(f"    D_L < D_S for all: {bool((d['D_L'] < d['D_S']).all())}")
    print(f"    u0 range: [{d['u0'].min():.3f}, {d['u0'].max():.3f}]")
    print(f"    log10 mass[Msun]: {pct(np.log10(mass))}")

    # (B) calendar ---------------------------------------------------------
    t0 = Time(d["t0"].to_numpy(float), format="jd")
    print("(B) t0 range:", t0.min().iso[:10], "->", t0.max().iso[:10])
    years = pd.Series(t0.datetime64).dt.year.value_counts().sort_index()
    print("    events per year:", dict(years))

    # (C) kinematics -------------------------------------------------------
    print("(C) D_L [pc]  :", pct(d["D_L"]))
    print("    D_S [pc]  :", pct(d["D_S"]))
    print("    mu_rel    :", pct(d["mu_rel"]))
    print(f"    fraction D_L < 1 kpc: {(d['D_L'] < 1000).mean():.4f}   "
          f"mu_rel > 30 mas/yr: {(d['mu_rel'] > 30).mean():.4f}")
    w = d["wtj_genulens"].to_numpy(float)
    if np.all(np.isfinite(w)) and np.all(w >= 0) and w.sum() > 0:
        te = d["tE"].to_numpy(float)
        print(f"    wtj: {pct(w)}")
        print(f"    median tE unweighted={np.median(te):.4g} d   "
              f"wtj-weighted={weighted_median(te, w):.4g} d")
        print(f"    median D_L unweighted={d['D_L'].median():.4g}   "
              f"wtj-weighted={weighted_median(d['D_L'].to_numpy(float), w):.4g}")

    # (D) source photometry ------------------------------------------------
    print("(D) Spearman vs logTe (blue = hot -> expected strongly negative):")
    for a, b in (("gmag", "imag"), ("F087mag", "F213mag")):
        colour = d[a] - d[b]
        print(f"    {a}-{b}: rho_S={colour.corr(d['logTe'], method='spearman'):+.3f}")
    diff = (d["F146mag"] - d["W149"]).abs()
    print(f"    |F146mag - W149|: max={diff.max():.3g}  median={diff.median():.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog")
    ap.add_argument("--types", nargs="+", default=["FFP", "BH"])
    a = ap.parse_args()

    d = pd.read_parquet(a.catalog, columns=COLUMNS)
    for system_type in a.types:
        audit(d[d["system_type"] == system_type].reset_index(drop=True), system_type)


if __name__ == "__main__":
    main()
