"""Phase 5 (EXP-P5-01): Strictly Fair 6-Way Synchronization Control Ablation,
High-Disturbance Adaptation Stress Test, and Independent PECE vs. Full-GL Cross-Verification.

(properly tuned linear PD baseline, uniform dt=0.005, T=25, identical disturbance)
and verifies Phase-1 Two-Stage Dual-Bound UUB & Volterra-Holder non-Zeno bounds on the canonical
chaotic financial system (a=3.0, b=0.1, c=1.0, alpha=0.88).
"""

from __future__ import annotations

import json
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
)
from src.phase5_control_suite import simulate_sync_ablation_variant


def high_stress_disturbance(ti: float) -> np.ndarray:
    """High-amplitude unknown persistent + multi-burst disturbance (||d||_inf ~ 3.5 >> kappa=0.35)
       designed to expose the genuine advantage of adaptive gain learning over fixed-gain SMC
       and tuned linear PD feedback.
    """
    b1 = 2.0 * np.exp(-0.5 * ((ti - 7.0) / 1.0) ** 2)
    b2 = 1.8 * np.exp(-0.5 * ((ti - 16.0) / 1.2) ** 2)
    return np.array(
        [
            1.6 * np.sin(1.4 * ti) + 0.9 * b1 - 0.8 * b2,
            -1.7 * np.cos(1.1 * ti) - 1.0 * b1 + 0.9 * b2,
            1.5 * np.sin(1.9 * ti) + 0.8 * b1 + 0.8 * b2,
        ],
        dtype=float,
    )


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 5 (EXP-P5-01): STRICTLY FAIR 6-WAY ABLATION + PECE/GL CROSS-CHECK")
    print("=" * 78)

    with open(os.path.join(ROOT, "configs", "exp05_phase5_control.json"), encoding="utf-8") as f:
        cfg_all = json.load(f)

    sys_p = cfg_all["canonical_chaotic_system"]
    ab = cfg_all["ablation_exp05_01"]

    base_cfg = ControlConfig(
        a=sys_p["a"],
        b=sys_p["b"],
        c=sys_p["c"],
        alpha=sys_p["alpha"],
        x0=tuple(ab["x0"]),
        y0=tuple(ab["y0"]),
        dt=ab["dt"],
        t_final=ab["t_final"],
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
        delta_u=ab["delta_u"],
        beta_aux=ab["beta_aux"],
        theta_dyn=ab["theta_dyn"],
        eta_init=ab["eta_init"],
    )

    modes = [
        "C0_OpenLoop",
        "C1_Tuned_Linear_PD",
        "C2_Continuous_ASMC",
        "C2p_Periodic_ASMC",
        "C3_FixedGain_StaticET",
        "C4_V1_Static_ET_ASMC",
        "C4q_QuadStatic_ET_ASMC",
        "C5_V1_Dynamic_ET_ASMC",
        "V0_Unmodified_Trigger",
    ]

    print(f"\n[1/3] Nominal Chaotic Regime (a={base_cfg.a}, b={base_cfg.b}, c={base_cfg.c}, alpha={base_cfg.alpha}, dt={base_cfg.dt}, T={base_cfg.t_final})")
    # Run dynamic first to determine exact equal-budget periodic stride (N / (n_trig_dyn - 1))
    res_dyn_nom = simulate_sync_ablation_variant(
        base_cfg, mode="C5_V1_Dynamic_ET_ASMC",
        uncert_fn=lambda st: default_uncertainty(st, 1.0),
        disturb_fn=default_disturbance,
        linear_pd_gain=tuple(ab["linear_pd_gain"]),
    )
    stride_nom = max(1, int(round(res_dyn_nom["metrics"]["n_steps"] / max(1, res_dyn_nom["metrics"]["n_triggers"] - 1))))

    nominal_results = {}
    traj_save = {}
    for m in modes:
        res = res_dyn_nom if m == "C5_V1_Dynamic_ET_ASMC" else simulate_sync_ablation_variant(
            base_cfg,
            mode=m,
            uncert_fn=lambda st: default_uncertainty(st, 1.0),
            disturb_fn=default_disturbance,
            linear_pd_gain=tuple(ab["linear_pd_gain"]),
            periodic_stride=stride_nom,
        )
        met = res["metrics"]
        if m in ("C4_V1_Static_ET_ASMC", "C5_V1_Dynamic_ET_ASMC"):
            c_sub = ControlConfig(**{**base_cfg.__dict__, "variant": "V1_static_eu" if "Static" in m else "V1_dynamic_eu"})
            rho_b = np.asarray(met["rho_true_bound"], dtype=float)
            met["dual_uub"] = compute_dual_uub_bounds(c_sub, rho_b)
            ss_idx = int(round(0.6 * met["n_steps"]))
            met["volterra_t_min_eff"] = compute_volterra_t_min_bound(
                c_sub, res["X"], res["Y"], res["E"], res["S"], res["RHO"], res["DIST_ACT"], res["U"], start_idx=ss_idx
            )
        nominal_results[m] = met
        traj_save["t"] = res["t"]
        traj_save[f"nom_{m}_E_norm"] = np.linalg.norm(res["E"], axis=1)
        traj_save[f"nom_{m}_U_norm"] = np.linalg.norm(res["U"], axis=1)
        traj_save[f"nom_{m}_trig"] = res["trigger_times"]
        print(
            f"  {m:23s} | fullRMSE={met['full_rmse_e']:.4f} | ssRMSE={met['ss_rmse_e']:.4f} | "
            f"ssMax|e|={met['ss_max_e']:.4f} | trig={met['n_triggers']:4d} ({met['update_saving_pct']:6.2f}%) | "
            f"minIET/dt={met['min_iet_over_dt']:6.1f} | effort={met['cum_control_effort']:6.2f}"
        )

    # [2/3] High-Disturbance Stress Test (gamma_ad=10.0 so adaptive learning actively cancels unknown ~3.5 disturbance)
    print("\n[2/3] High-Disturbance Stress Test (||d||_inf ~ 3.5 >> kappa=0.35, gamma_ad=10.0)")
    stress_cfg = ControlConfig(**{**base_cfg.__dict__, "gamma_ad": (10.0, 10.0, 10.0)})
    res_dyn_str = simulate_sync_ablation_variant(
        stress_cfg, mode="C5_V1_Dynamic_ET_ASMC",
        uncert_fn=lambda st: default_uncertainty(st, 1.0),
        disturb_fn=high_stress_disturbance,
        linear_pd_gain=tuple(ab["linear_pd_gain"]),
    )
    stride_str = max(1, int(round(res_dyn_str["metrics"]["n_steps"] / max(1, res_dyn_str["metrics"]["n_triggers"] - 1))))
    stress_modes = [
        "C1_Tuned_Linear_PD",
        "C2_Continuous_ASMC",
        "C2p_Periodic_ASMC",
        "C3_FixedGain_StaticET",
        "C4_V1_Static_ET_ASMC",
        "C4q_QuadStatic_ET_ASMC",
        "C5_V1_Dynamic_ET_ASMC",
    ]
    stress_results = {}
    for m in stress_modes:
        res = res_dyn_str if m == "C5_V1_Dynamic_ET_ASMC" else simulate_sync_ablation_variant(
            stress_cfg,
            mode=m,
            uncert_fn=lambda st: default_uncertainty(st, 1.0),
            disturb_fn=high_stress_disturbance,
            linear_pd_gain=tuple(ab["linear_pd_gain"]),
            periodic_stride=stride_str,
        )
        met = res["metrics"]
        if m in ("C4_V1_Static_ET_ASMC", "C5_V1_Dynamic_ET_ASMC"):
            c_sub = ControlConfig(**{**stress_cfg.__dict__, "variant": "V1_static_eu" if "Static" in m else "V1_dynamic_eu"})
            rho_b = np.asarray(met["rho_true_bound"], dtype=float)
            met["dual_uub"] = compute_dual_uub_bounds(c_sub, rho_b)
        stress_results[m] = met
        traj_save[f"stress_{m}_E_norm"] = np.linalg.norm(res["E"], axis=1)
        traj_save[f"stress_{m}_RHO_mean"] = np.mean(res["RHO"], axis=1)
        traj_save[f"stress_{m}_trig"] = res["trigger_times"]
        print(
            f"  {m:23s} | fullRMSE={met['full_rmse_e']:.4f} | ssRMSE={met['ss_rmse_e']:.4f} | "
            f"ssMax|e|={met['ss_max_e']:.4f} | maxRho={met['max_rho_hat']:.2f} | "
            f"trig={met['n_triggers']:4d} ({met['update_saving_pct']:6.2f}%) | minIET/dt={met['min_iet_over_dt']:5.1f}"
        )

    # [3/3] Independent PECE vs. Full-Memory GL Cross-Verification on Nominal & Stress Closed-Loop Runs
    print("\n[3/3] Independent PECE vs. Full-Memory GL Cross-Verification")
    gl_crosscheck = {}
    for label, cfg_use, dist_fn in [
        ("nominal", base_cfg, default_disturbance),
        ("high_stress", stress_cfg, high_stress_disturbance),
    ]:
        gl_cfg = ControlConfig(**{**cfg_use.__dict__, "solver": "gl"})
        gl_crosscheck[label] = {}
        for m in ["C1_Tuned_Linear_PD", "C2_Continuous_ASMC", "C4_V1_Static_ET_ASMC", "C5_V1_Dynamic_ET_ASMC"]:
            res_p = simulate_sync_ablation_variant(cfg_use, mode=m, disturb_fn=dist_fn, linear_pd_gain=tuple(ab["linear_pd_gain"]))
            res_g = simulate_sync_ablation_variant(gl_cfg, mode=m, disturb_fn=dist_fn, linear_pd_gain=tuple(ab["linear_pd_gain"]))
            diff_e = float(np.max(np.abs(np.linalg.norm(res_p["E"], axis=1) - np.linalg.norm(res_g["E"], axis=1))))
            gl_crosscheck[label][m] = {
                "pece_ss_rmse": round(res_p["metrics"]["ss_rmse_e"], 5),
                "gl_ss_rmse": round(res_g["metrics"]["ss_rmse_e"], 5),
                "pece_triggers": res_p["metrics"]["n_triggers"],
                "gl_triggers": res_g["metrics"]["n_triggers"],
                "max_abs_err_norm_diff": round(diff_e, 5),
                "gl_lyap_env_holds": res_g["metrics"].get("lyapunov_envelope_holds"),
            }
            print(
                f"  [{label:11s}] {m:22s} | PECE ssRMSE={res_p['metrics']['ss_rmse_e']:.4f} vs GL={res_g['metrics']['ss_rmse_e']:.4f} | "
                f"maxDiff={diff_e:.4f} | trig {res_p['metrics']['n_triggers']} vs {res_g['metrics']['n_triggers']} | GL V<=Venv={res_g['metrics'].get('lyapunov_envelope_holds')}"
            )

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P5-01",
        "runtime_seconds": elapsed,
        "system": sys_p,
        "nominal_ablation": nominal_results,
        "high_stress_ablation": stress_results,
        "pece_vs_gl_crosscheck": gl_crosscheck,
    }
    json_path = os.path.join(ROOT, "results", "exp05_phase5_ablation.json")
    npz_path = os.path.join(ROOT, "results", "exp05_phase5_ablation_traj.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **traj_save)
    print(f"\nCOMPLETED EXP-P5-01 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
