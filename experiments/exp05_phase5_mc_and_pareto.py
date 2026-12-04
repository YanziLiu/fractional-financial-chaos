"""Phase 5 (EXP-P5-03): 200-Run Stratified Monte Carlo Continuous Non-Zeno Audit
and Uniform (dt=0.005, T=20.0) Parameter Sensitivity & Communication-Accuracy Pareto Front.

Contents:
  - A 200-run dt=0.005 full-memory PECE audit verifying: (i) T_min / dt distribution,
    (ii) exact Phase-1 Two-Stage Dual-Bound holding rate, (iii) Lyapunov V <= V_env rate,
    (iv) analytical Volterra-Holder continuous non-Zeno bound tau*_eff > 0, and
    (v) 3-level dt-refinement on the tightest worst-case MC seed.
  - Strictly uniform (dt=0.005, T=20.0) Pareto sweep across Static vs Dynamic ET-ASMC,
    plus dynamic decay beta_aux and adaptive leakage mu_sigma sensitivity sweeps.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.control_variants import (
    ControlConfig,
    compute_dual_uub_bounds,
    compute_volterra_t_min_bound,
    default_disturbance,
    default_uncertainty,
    simulate_sync_control,
)


def make_random_disturbance(rng: np.random.Generator):
    """Generate a smooth bounded multi-sine + burst disturbance with peak norm in ~[0.9, 2.2]."""
    amp_sin = rng.uniform(0.15, 0.45, size=3)
    freq = rng.uniform(0.8, 2.4, size=3)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=3)
    amp_b = rng.uniform(0.6, 1.3, size=3) * rng.choice([-1.0, 1.0], size=3)
    t_burst = float(rng.uniform(4.0, 10.5))
    w_burst = float(rng.uniform(0.6, 1.3))

    def d_fn(ti: float) -> np.ndarray:
        b = math.exp(-0.5 * ((ti - t_burst) / w_burst) ** 2)
        return amp_sin * np.sin(freq * ti + phase) + amp_b * b

    return d_fn, {"t_burst": round(t_burst, 3), "w_burst": round(w_burst, 3)}


def sample_mc_scenario(idx: int, rng: np.random.Generator) -> dict:
    """Stratified sampling across 4 distinct chaotic/multistable regimes (50 runs each = 200 total)."""
    stratum = idx // 50
    if stratum == 0:
        regime = "R3_Canonical_HighA"
        a = float(rng.uniform(2.6, 3.4))
        b = float(rng.uniform(0.08, 0.14))
        c = 1.0
        alpha = float(rng.uniform(0.86, 0.96))
    elif stratum == 1:
        regime = "R3_LowA_Chaos"
        a = float(rng.uniform(0.8, 1.4))
        b = float(rng.uniform(0.08, 0.14))
        c = 1.0
        alpha = float(rng.uniform(0.90, 0.98))
    elif stratum == 2:
        regime = "R2b_Multistable_Regime"
        a = float(rng.uniform(0.15, 0.40))
        b = float(rng.uniform(0.08, 0.12))
        c = float(rng.uniform(1.15, 1.30))
        alpha = float(rng.uniform(0.88, 0.96))
    else:
        regime = "R4_SubUnityC_Chaos"
        a = float(rng.uniform(0.4, 1.2))
        b = float(rng.uniform(0.08, 0.14))
        c = float(rng.uniform(0.75, 0.92))
        alpha = float(rng.uniform(0.88, 0.96))

    x0 = rng.uniform([-0.8, 0.8, -0.8], [0.8, 2.2, 0.8])
    e0 = rng.uniform(-2.0, 2.0, size=3)
    y0 = x0 + e0
    u_scale = float(rng.uniform(0.6, 1.4))
    return {
        "run_id": idx,
        "regime": regime,
        "a": round(a, 4),
        "b": round(b, 4),
        "c": round(c, 4),
        "alpha": round(alpha, 4),
        "x0": [round(float(v), 4) for v in x0],
        "y0": [round(float(v), 4) for v in y0],
        "e0_norm": round(float(np.linalg.norm(e0)), 4),
        "uncert_scale": round(u_scale, 4),
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 5 (EXP-P5-03): 200-RUN NON-ZENO MONTE CARLO & UNIFORM PARETO FRONT")
    print("=" * 78)

    with open(os.path.join(ROOT, "configs", "exp05_phase5_control.json"), encoding="utf-8") as f:
        cfg_all = json.load(f)

    mc_p = cfg_all["monte_carlo_exp05_03"]
    ab = cfg_all["ablation_exp05_01"]
    sys_p = cfg_all["canonical_chaotic_system"]
    seed = int(cfg_all["base_seed"])
    rng = np.random.default_rng(seed)

    n_runs = int(mc_p["n_runs"])
    dt_mc = float(mc_p["dt"])
    tf_mc = float(mc_p["t_final"])

    print(f"\n[1/4] Running {n_runs} stratified full-memory PECE Monte Carlo trials (dt={dt_mc}, T={tf_mc}, seed={seed})...")
    mc_rows = []
    worst_min_iet = float("inf")
    worst_scenario = None
    worst_dist_params = None
    static_subset_rows = []

    for i in range(n_runs):
        sc = sample_mc_scenario(i, rng)
        # Keep deterministic child RNG per trial so worst-case seed is 100% replayable
        trial_seed = seed + 1000 + i
        d_fn, d_meta = make_random_disturbance(np.random.default_rng(trial_seed))
        u_scale = sc["uncert_scale"]

        c_dyn = ControlConfig(
            a=sc["a"],
            b=sc["b"],
            c=sc["c"],
            alpha=sc["alpha"],
            x0=tuple(sc["x0"]),
            y0=tuple(sc["y0"]),
            dt=dt_mc,
            t_final=tf_mc,
            variant="V1_dynamic_eu",
            solver="pece",
            lam=tuple(ab["lam"]),
            k_gain=tuple(ab["k_gain"]),
            kappa_sw=tuple(ab["kappa_sw"]),
            eta_exp=tuple(ab["eta_exp"]),
            delta_sat=ab["delta_sat"],
            gamma_ad=(2.0, 2.0, 2.0),
            mu_sigma=tuple(ab["mu_sigma"]),
            rho_init=tuple(ab["rho_init"]),
            sigma_u=ab["sigma_u"],
            delta_u=ab["delta_u"],
            beta_aux=ab["beta_aux"],
            theta_dyn=ab["theta_dyn"],
            eta_init=ab["eta_init"],
        )
        res = simulate_sync_control(c_dyn, uncert_fn=lambda st, s=u_scale: default_uncertainty(st, s), disturb_fn=d_fn)
        met = res["metrics"]
        rho_b = np.asarray(met["rho_true_bound"], dtype=float)
        dual = compute_dual_uub_bounds(c_dyn, rho_b)
        ss_idx = int(round(0.6 * met["n_steps"]))
        volt = compute_volterra_t_min_bound(
            c_dyn, res["X"], res["Y"], res["E"], res["S"], res["RHO"], res["DIST_ACT"], res["U"], start_idx=ss_idx
        )

        hit_floor = bool(met["min_iet_over_dt"] <= 1.01)
        row = {
            **sc,
            "trial_seed": trial_seed,
            "d_max_l2": round(float(np.max(np.linalg.norm(res["DIST_ACT"], axis=1))), 4),
            "ss_rmse_e": round(met["ss_rmse_e"], 5),
            "ss_max_s": round(met["ss_max_s"], 5),
            "post_burst_max_s": round(met["post_burst_max_s"], 5),
            "s_uub_dual": dual["s_uub_dual"],
            "dual_bound_holds": bool(met["post_burst_max_s"] <= dual["s_uub_dual"] + 1e-4),
            "lyapunov_env_holds": bool(met["lyapunov_envelope_holds"]),
            "min_eta": round(met["min_eta"], 5),
            "max_rho_hat": round(met["max_rho_hat"], 4),
            "n_triggers": int(met["n_triggers"]),
            "update_saving_pct": met["update_saving_pct"],
            "min_iet": round(met["min_iet"], 5),
            "min_iet_over_dt": round(met["min_iet_over_dt"], 2),
            "mean_iet": round(met["mean_iet"], 5),
            "hit_dt_floor": hit_floor,
            "volterra_tau_eff": volt["T_min_exact_root"],
            "cum_control_effort": round(met["cum_control_effort"], 3),
        }
        mc_rows.append(row)

        if met["min_iet"] < worst_min_iet:
            worst_min_iet = met["min_iet"]
            worst_scenario = sc
            worst_dist_params = trial_seed

        # Matched 40-run Static vs Dynamic head-to-head comparison (10 per stratum)
        if (i % 5) == 0:
            c_stat = ControlConfig(**{**c_dyn.__dict__, "variant": "V1_static_eu"})
            res_s = simulate_sync_control(c_stat, uncert_fn=lambda st, s=u_scale: default_uncertainty(st, s), disturb_fn=d_fn)
            ms = res_s["metrics"]
            static_subset_rows.append({
                "run_id": i,
                "regime": sc["regime"],
                "dyn_triggers": met["n_triggers"],
                "stat_triggers": ms["n_triggers"],
                "dyn_min_iet_dt": round(met["min_iet_over_dt"], 2),
                "stat_min_iet_dt": round(ms["min_iet_over_dt"], 2),
                "dyn_ss_rmse": round(met["ss_rmse_e"], 5),
                "stat_ss_rmse": round(ms["ss_rmse_e"], 5),
            })

        if (i + 1) % 50 == 0:
            sub = mc_rows[i - 49 : i + 1]
            fl_cnt = sum(1 for r in sub if r["hit_dt_floor"])
            print(
                f"  Completed {i + 1:3d}/{n_runs} ({sc['regime']:22s}) | "
                f"med ssRMSE={np.median([r['ss_rmse_e'] for r in sub]):.4f} | "
                f"med saving={np.median([r['update_saving_pct'] for r in sub]):.2f}% | "
                f"min(T_min/dt)={min(r['min_iet_over_dt'] for r in sub):.1f} | floor_hits={fl_cnt}/50"
            )

    # Save full 200-row CSV for 100% auditability
    csv_path = os.path.join(ROOT, "results", "exp05_phase5_mc200_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mc_rows)

    # Aggregate 200-run summary statistics
    ss_rmses = np.array([r["ss_rmse_e"] for r in mc_rows])
    savings = np.array([r["update_saving_pct"] for r in mc_rows])
    min_iets = np.array([r["min_iet"] for r in mc_rows])
    min_iet_dts = np.array([r["min_iet_over_dt"] for r in mc_rows])
    taus = np.array([r["volterra_tau_eff"] for r in mc_rows])
    floor_hits = int(sum(1 for r in mc_rows if r["hit_dt_floor"]))
    lyap_pass = int(sum(1 for r in mc_rows if r["lyapunov_env_holds"]))
    dual_pass = int(sum(1 for r in mc_rows if r["dual_bound_holds"]))
    eta_pos = int(sum(1 for r in mc_rows if r["min_eta"] >= -1e-6))

    mc_summary = {
        "n_runs": n_runs,
        "dt": dt_mc,
        "t_final": tf_mc,
        "ss_rmse_mean": round(float(np.mean(ss_rmses)), 5),
        "ss_rmse_median": round(float(np.median(ss_rmses)), 5),
        "ss_rmse_p95": round(float(np.quantile(ss_rmses, 0.95)), 5),
        "ss_rmse_max": round(float(np.max(ss_rmses)), 5),
        "update_saving_mean_pct": round(float(np.mean(savings)), 3),
        "update_saving_min_pct": round(float(np.min(savings)), 3),
        "update_saving_max_pct": round(float(np.max(savings)), 3),
        "min_iet_min": round(float(np.min(min_iets)), 5),
        "min_iet_median": round(float(np.median(min_iets)), 5),
        "min_iet_over_dt_min": round(float(np.min(min_iet_dts)), 2),
        "min_iet_over_dt_p05": round(float(np.quantile(min_iet_dts, 0.05)), 2),
        "min_iet_over_dt_median": round(float(np.median(min_iet_dts)), 2),
        "hit_dt_floor_count": floor_hits,
        "hit_dt_floor_pct": round(100.0 * floor_hits / n_runs, 2),
        "lyapunov_env_holds_count": lyap_pass,
        "dual_bound_holds_count": dual_pass,
        "eta_nonnegative_count": eta_pos,
        "volterra_tau_eff_min": round(float(np.min(taus)), 6),
        "volterra_tau_eff_median": round(float(np.median(taus)), 6),
        "static_vs_dynamic_40run_summary": {
            "n_paired": len(static_subset_rows),
            "static_floor_hits": int(sum(1 for r in static_subset_rows if r["stat_min_iet_dt"] <= 1.01)),
            "dynamic_floor_hits": int(sum(1 for r in static_subset_rows if r["dyn_min_iet_dt"] <= 1.01)),
            "static_median_min_iet_dt": round(float(np.median([r["stat_min_iet_dt"] for r in static_subset_rows])), 2),
            "dynamic_median_min_iet_dt": round(float(np.median([r["dyn_min_iet_dt"] for r in static_subset_rows])), 2),
            "static_mean_triggers": round(float(np.mean([r["stat_triggers"] for r in static_subset_rows])), 1),
            "dynamic_mean_triggers": round(float(np.mean([r["dyn_triggers"] for r in static_subset_rows])), 1),
        },
    }
    print("\n--- 200-RUN MONTE CARLO AGGREGATE SUMMARY ---")
    print(json.dumps(mc_summary, indent=2))

    # [2/4] 3-Level dt-Refinement on the Single Tightest Worst-Case MC Trial!
    print(f"\n[2/4] 3-Level dt-Refinement on Tightest Worst-Case MC Run (run_id={worst_scenario['run_id']}, regime={worst_scenario['regime']})...")
    worst_refinement = []
    for dt_ref in [0.005, 0.0025, 0.00125]:
        d_fn_w, _ = make_random_disturbance(np.random.default_rng(worst_dist_params))
        u_sc_w = worst_scenario["uncert_scale"]
        c_w = ControlConfig(
            a=worst_scenario["a"],
            b=worst_scenario["b"],
            c=worst_scenario["c"],
            alpha=worst_scenario["alpha"],
            x0=tuple(worst_scenario["x0"]),
            y0=tuple(worst_scenario["y0"]),
            dt=dt_ref,
            t_final=tf_mc,
            variant="V1_dynamic_eu",
            solver="pece",
            lam=tuple(ab["lam"]),
            k_gain=tuple(ab["k_gain"]),
            kappa_sw=tuple(ab["kappa_sw"]),
            eta_exp=tuple(ab["eta_exp"]),
            delta_sat=ab["delta_sat"],
            gamma_ad=(2.0, 2.0, 2.0),
            mu_sigma=tuple(ab["mu_sigma"]),
            rho_init=tuple(ab["rho_init"]),
            sigma_u=ab["sigma_u"],
            delta_u=ab["delta_u"],
            beta_aux=ab["beta_aux"],
            theta_dyn=ab["theta_dyn"],
            eta_init=ab["eta_init"],
        )
        rw = simulate_sync_control(c_w, uncert_fn=lambda st, s=u_sc_w: default_uncertainty(st, s), disturb_fn=d_fn_w)
        mw = rw["metrics"]
        rec = {
            "dt": dt_ref,
            "n_triggers": mw["n_triggers"],
            "min_iet": round(mw["min_iet"], 6),
            "min_iet_over_dt": round(mw["min_iet_over_dt"], 2),
            "ss_rmse_e": round(mw["ss_rmse_e"], 5),
        }
        worst_refinement.append(rec)
        print(f"  dt={dt_ref:.5f} | min_iet={rec['min_iet']:.5f}s ({rec['min_iet_over_dt']:5.1f} * dt) | trig={rec['n_triggers']} | ssRMSE={rec['ss_rmse_e']:.4f}")

    # [3/4] Uniform (dt=0.005, T=20.0) Communication-Accuracy Pareto Front (Static vs Dynamic)
    dt_p = float(mc_p["pareto_dt"])
    tf_p = float(mc_p["pareto_t_final"])
    print(f"\n[3/4] Uniform Pareto Sweep across delta_u (dt={dt_p}, T={tf_p}, canonical a=3, b=0.1, c=1, alpha=0.88)...")
    pareto_rows = []
    for du in mc_p["delta_u_grid"]:
        for var in ["V1_static_eu", "V1_dynamic_eu"]:
            cp = ControlConfig(
                a=sys_p["a"],
                b=sys_p["b"],
                c=sys_p["c"],
                alpha=sys_p["alpha"],
                x0=tuple(ab["x0"]),
                y0=tuple(ab["y0"]),
                dt=dt_p,
                t_final=tf_p,
                variant=var,
                solver="pece",
                lam=tuple(ab["lam"]),
                k_gain=tuple(ab["k_gain"]),
                kappa_sw=tuple(ab["kappa_sw"]),
                eta_exp=tuple(ab["eta_exp"]),
                delta_sat=ab["delta_sat"],
                gamma_ad=tuple(ab["gamma_ad"]),
                mu_sigma=tuple(ab["mu_sigma"]),
                rho_init=tuple(ab["rho_init"]),
                sigma_u=ab["sigma_u"],
                delta_u=float(du),
                beta_aux=ab["beta_aux"],
                theta_dyn=ab["theta_dyn"],
                eta_init=ab["eta_init"],
            )
            rp = simulate_sync_control(cp, uncert_fn=lambda st: default_uncertainty(st, 1.0), disturb_fn=default_disturbance)
            mp = rp["metrics"]
            pareto_rows.append({
                "variant": var,
                "delta_u": float(du),
                "n_triggers": mp["n_triggers"],
                "update_saving_pct": mp["update_saving_pct"],
                "ss_rmse_e": round(mp["ss_rmse_e"], 5),
                "min_iet": round(mp["min_iet"], 5),
                "min_iet_over_dt": round(mp["min_iet_over_dt"], 2),
                "cum_control_effort": round(mp["cum_control_effort"], 3),
                "lyapunov_env_holds": bool(mp["lyapunov_envelope_holds"]),
            })
            print(
                f"  {var:14s} | delta_u={du:5.3f} | trig={mp['n_triggers']:4d} ({mp['update_saving_pct']:6.2f}%) | "
                f"ssRMSE={mp['ss_rmse_e']:.4f} | minIET/dt={mp['min_iet_over_dt']:5.1f}"
            )

    # [4/4] Parameter Sensitivity Sweeps (beta_aux and mu_sigma) on exact same uniform (dt=0.005, T=20.0)
    print(f"\n[4/4] Uniform Sensitivity Sweeps (beta_aux and mu_sigma, dt={dt_p}, T={tf_p})...")
    beta_sens = []
    for bv in mc_p["beta_aux_grid"]:
        cb = ControlConfig(
            a=sys_p["a"], b=sys_p["b"], c=sys_p["c"], alpha=sys_p["alpha"],
            x0=tuple(ab["x0"]), y0=tuple(ab["y0"]), dt=dt_p, t_final=tf_p,
            variant="V1_dynamic_eu", solver="pece",
            lam=tuple(ab["lam"]), k_gain=tuple(ab["k_gain"]), kappa_sw=tuple(ab["kappa_sw"]),
            eta_exp=tuple(ab["eta_exp"]), delta_sat=ab["delta_sat"],
            gamma_ad=tuple(ab["gamma_ad"]), mu_sigma=tuple(ab["mu_sigma"]), rho_init=tuple(ab["rho_init"]),
            sigma_u=ab["sigma_u"], delta_u=ab["delta_u"], beta_aux=float(bv), theta_dyn=ab["theta_dyn"], eta_init=ab["eta_init"],
        )
        rb = simulate_sync_control(cb, uncert_fn=lambda st: default_uncertainty(st, 1.0), disturb_fn=default_disturbance)
        mb = rb["metrics"]
        beta_sens.append({
            "beta_aux": float(bv),
            "n_triggers": mb["n_triggers"],
            "update_saving_pct": mb["update_saving_pct"],
            "ss_rmse_e": round(mb["ss_rmse_e"], 5),
            "min_iet_over_dt": round(mb["min_iet_over_dt"], 2),
            "min_eta": round(mb["min_eta"], 5),
        })

    mu_sens = []
    for mv in mc_p["mu_sigma_grid"]:
        cm = ControlConfig(
            a=sys_p["a"], b=sys_p["b"], c=sys_p["c"], alpha=sys_p["alpha"],
            x0=tuple(ab["x0"]), y0=tuple(ab["y0"]), dt=dt_p, t_final=tf_p,
            variant="V1_dynamic_eu", solver="pece",
            lam=tuple(ab["lam"]), k_gain=tuple(ab["k_gain"]), kappa_sw=tuple(ab["kappa_sw"]),
            eta_exp=tuple(ab["eta_exp"]), delta_sat=ab["delta_sat"],
            gamma_ad=tuple(ab["gamma_ad"]), mu_sigma=(float(mv), float(mv), float(mv)), rho_init=tuple(ab["rho_init"]),
            sigma_u=ab["sigma_u"], delta_u=ab["delta_u"], beta_aux=ab["beta_aux"], theta_dyn=ab["theta_dyn"], eta_init=ab["eta_init"],
        )
        rm = simulate_sync_control(cm, uncert_fn=lambda st: default_uncertainty(st, 1.0), disturb_fn=default_disturbance)
        mm = rm["metrics"]
        mu_sens.append({
            "mu_sigma": float(mv),
            "n_triggers": mm["n_triggers"],
            "update_saving_pct": mm["update_saving_pct"],
            "ss_rmse_e": round(mm["ss_rmse_e"], 5),
            "max_rho_hat": round(mm["max_rho_hat"], 4),
            "final_rho_mean": round(mm["final_rho_mean"], 4),
            "min_iet_over_dt": round(mm["min_iet_over_dt"], 2),
        })

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P5-03",
        "runtime_seconds": elapsed,
        "base_seed": seed,
        "mc_summary": mc_summary,
        "worst_case_mc_scenario": worst_scenario,
        "worst_case_dt_refinement": worst_refinement,
        "pareto_uniform_sweep": pareto_rows,
        "sensitivity_beta_aux": beta_sens,
        "sensitivity_mu_sigma": mu_sens,
        "static_vs_dynamic_paired_40": static_subset_rows,
    }
    json_path = os.path.join(ROOT, "results", "exp05_phase5_mc_and_pareto.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nCOMPLETED EXP-P5-03 in {elapsed:.2f}s -> saved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
