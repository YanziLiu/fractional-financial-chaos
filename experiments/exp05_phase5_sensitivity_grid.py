"""Phase 5 (EXP-P5-03b): joint (beta_aux, mu_sigma) sensitivity map of dynamic ET-ASMC.

Extends the one-at-a-time sensitivity sweeps of exp05_phase5_mc_and_pareto.py ([4/4]) to the full
grid beta_aux_grid x mu_sigma_grid, with the same configuration, uniform step and horizon
(pareto_dt, pareto_t_final), disturbance and uncertainty. The cross beta_aux = 1.0 /
mu_sigma = 0.15 reproduces the stored one-at-a-time values exactly.
Output: results/exp05_phase5_sensitivity_grid.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.control_variants import (
    ControlConfig,
    default_disturbance,
    default_uncertainty,
    simulate_sync_control,
)


def _cfg():
    with open(os.path.join(ROOT, "configs", "exp05_phase5_control.json"), encoding="utf-8") as f:
        return json.load(f)


def _unit_uncertainty(st):
    return default_uncertainty(st, 1.0)


def _run(job):
    bv, mv = job
    cfg = _cfg()
    mc_p, ab, sys_p = cfg["monte_carlo_exp05_03"], cfg["ablation_exp05_01"], cfg["canonical_chaotic_system"]
    c = ControlConfig(
        a=sys_p["a"], b=sys_p["b"], c=sys_p["c"], alpha=sys_p["alpha"],
        x0=tuple(ab["x0"]), y0=tuple(ab["y0"]), dt=float(mc_p["pareto_dt"]),
        t_final=float(mc_p["pareto_t_final"]), variant="V1_dynamic_eu", solver="pece",
        lam=tuple(ab["lam"]), k_gain=tuple(ab["k_gain"]), kappa_sw=tuple(ab["kappa_sw"]),
        eta_exp=tuple(ab["eta_exp"]), delta_sat=ab["delta_sat"],
        gamma_ad=tuple(ab["gamma_ad"]), mu_sigma=(float(mv),) * 3, rho_init=tuple(ab["rho_init"]),
        sigma_u=ab["sigma_u"], delta_u=ab["delta_u"], beta_aux=float(bv), theta_dyn=ab["theta_dyn"],
        eta_init=ab["eta_init"],
    )
    m = simulate_sync_control(c, uncert_fn=_unit_uncertainty, disturb_fn=default_disturbance)["metrics"]
    return {
        "beta_aux": float(bv),
        "mu_sigma": float(mv),
        "n_triggers": m["n_triggers"],
        "update_saving_pct": m["update_saving_pct"],
        "ss_rmse_e": round(m["ss_rmse_e"], 5),
        "min_iet_over_dt": round(m["min_iet_over_dt"], 2),
        "max_rho_hat": round(m["max_rho_hat"], 4),
    }


def main():
    t0 = time.time()
    mc_p = _cfg()["monte_carlo_exp05_03"]
    jobs = [(b, m) for b in mc_p["beta_aux_grid"] for m in mc_p["mu_sigma_grid"]]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = pool.map(_run, jobs)
    out = {
        "experiment_id": "EXP-P5-03b",
        "beta_aux_grid": mc_p["beta_aux_grid"],
        "mu_sigma_grid": mc_p["mu_sigma_grid"],
        "rows": rows,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    with open(os.path.join(ROOT, "results", "exp05_phase5_sensitivity_grid.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for r in rows:
        print(r)
    print(f"done in {out['runtime_seconds']} s")


if __name__ == "__main__":
    main()
