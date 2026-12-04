"""Phase 3 (EXP-P3-01b): fine one-parameter bifurcation scans for the structural counterfactuals.

Refines the six-point grids of Exp 1 in exp03_phase3_mechanism_audit.py into bifurcation diagrams
(local maxima of x on the post-transient window) versus
  * the linear financing weight beta_lin, unshifted and E_+-preserving variants, and
  * the Phillips-curve slope kappa_PC,
at the canonical chaotic slice (a, b, c, alpha) = (3.0, 0.1, 1.0, 0.85), with the same solver,
step, horizon and initial state as Exp 1. Output: results/exp03_phase3_bifurcation_scans.npz.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.economic_correspondence import simulate_perturbed_pece
from src.financial_dynamics import extract_local_maxima

RES_DIR = os.path.join(ROOT, "results")


def _cfg():
    with open(os.path.join(RES_DIR, "exp03_phase3_economics.json"), "r", encoding="utf-8") as f:
        return json.load(f)["config"]["perturbation_audit"]


def _run(job):
    kind, value = job
    p = _cfg()
    a, b, c, alpha = p["a"], p["b"], p["c"], p["alpha"]
    dt, t_tr, t_ev = p["dt"], p["t_transient"], p["t_eval"]
    x_star = math.sqrt(1.0 - a * b - b / c)
    kw = dict(gamma_x=2.0 * x_star, y_ref=a + 1.0 / c)
    if kind == "kappa":
        kw.update(beta_lin=0.0, kappa_pc=value)
    else:
        kw.update(beta_lin=value, kappa_pc=0.0, eq_preserving=(kind == "beta_eq"))
    _, X, ok = simulate_perturbed_pece(a, b, c, alpha, np.array([0.5, 2.0, -0.5]), dt, t_tr + t_ev, **kw)
    if not ok:
        return kind, value, None, None
    xt = X[int(round(t_tr / dt)):, 0]
    mx = extract_local_maxima(xt)
    if len(mx) == 0:                      # monotone approach to an equilibrium
        mx = np.array([xt[-1]])
    return kind, value, mx, float(np.ptp(xt))


def main():
    t0 = time.time()
    beta = np.round(np.arange(0.0, 0.9501, 0.005), 4)
    kappa = np.round(np.arange(0.0, 0.8001, 0.005), 4)
    jobs = [("beta", v) for v in beta] + [("beta_eq", v) for v in beta] + [("kappa", v) for v in kappa]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        out = pool.map(_run, jobs, chunksize=4)
    arrays = {}
    for kind in ("beta", "beta_eq", "kappa"):
        rows = [r for r in out if r[0] == kind]
        par = np.concatenate([np.full(len(r[2]), r[1]) for r in rows if r[2] is not None])
        xmax = np.concatenate([r[2] for r in rows if r[2] is not None])
        arrays[f"{kind}_par"] = par
        arrays[f"{kind}_xmax"] = xmax
        arrays[f"{kind}_grid"] = np.array([r[1] for r in rows])
        arrays[f"{kind}_ptp"] = np.array([np.nan if r[3] is None else r[3] for r in rows])
        arrays[f"{kind}_bounded"] = np.array([r[2] is not None for r in rows])
    np.savez_compressed(os.path.join(RES_DIR, "exp03_phase3_bifurcation_scans.npz"), **arrays)
    for kind in ("beta", "beta_eq", "kappa"):
        g, ptp, bd = arrays[f"{kind}_grid"], arrays[f"{kind}_ptp"], arrays[f"{kind}_bounded"]
        osc = g[bd & (ptp > 0.5)]
        print(f"{kind}: {len(g)} values, unbounded at {g[~bd].tolist()[:3]}..., "
              f"ptp>0.5 up to {osc.max() if len(osc) else None}, "
              f"ptp>0.5 beyond first quiet value: {sorted(set(osc[osc > g[bd & (ptp < 0.5)].min()].tolist())) if (bd & (ptp < 0.5)).any() else []}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
