"""Phase 5 (EXP-P5-02): Drive-Response Synchronization Disturbance Rejection Under
Real Official US & China Historical Crisis Shock Waveforms.

Strictly enforces Decision 2 (synchronization disturbance rejection, NEVER macro stabilization)
by running BOTH:
  - Mode A (matched_peak): Exact identical peak disturbance norm ||d||_max = 2.0 across ALL 5 crises
                           (no amplitude confounding between US & China shocks).
  - Mode B (empirical_scale): Common global scaling (0.65) preserving true relative empirical shock
                              intensities from Phase-4 harmonized BIS quarterly triplets.
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.control_variants import ControlConfig, default_uncertainty
from src.phase5_control_suite import build_historical_shock_waveform, simulate_sync_ablation_variant


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 5 (EXP-P5-02): REAL HISTORICAL CRISIS DISTURBANCE SYNC REPLAYS")
    print("=" * 78)

    with open(os.path.join(ROOT, "configs", "exp05_phase5_control.json"), encoding="utf-8") as f:
        cfg_all = json.load(f)

    us_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "us_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    cn_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "cn_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)

    # Exact harmonized BIS-credit definitions for BOTH US and China (zero variable conflation!)
    us_cols = ["fedfunds", "bis_priv_credit_gdp_d4", "cpi_yoy_pct"]
    cn_cols = ["bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"]

    sys_p = cfg_all["canonical_chaotic_system"]
    ab = cfg_all["ablation_exp05_01"]
    hr = cfg_all["historical_replays_exp05_02"]

    base_cfg = ControlConfig(
        a=sys_p["a"],
        b=sys_p["b"],
        c=sys_p["c"],
        alpha=sys_p["alpha"],
        x0=tuple(ab["x0"]),
        y0=tuple(ab["y0"]),
        dt=hr["dt"],
        t_final=hr["t_final"],
        solver="pece",
        lam=tuple(ab["lam"]),
        k_gain=tuple(ab["k_gain"]),
        kappa_sw=tuple(ab["kappa_sw"]),
        eta_exp=tuple(ab["eta_exp"]),
        delta_sat=ab["delta_sat"],
        gamma_ad=(5.0, 5.0, 5.0),
        mu_sigma=tuple(ab["mu_sigma"]),
        rho_init=tuple(ab["rho_init"]),
        sigma_u=ab["sigma_u"],
        delta_u=ab["delta_u"],
        beta_aux=ab["beta_aux"],
        theta_dyn=ab["theta_dyn"],
        eta_init=ab["eta_init"],
    )

    controllers = ["C1_Tuned_Linear_PD", "C2_Continuous_ASMC", "C4_V1_Static_ET_ASMC", "C5_V1_Dynamic_ET_ASMC"]
    results = {"matched_peak": {}, "empirical_scale": {}}
    traj_save = {}

    for replay_mode in ["matched_peak", "empirical_scale"]:
        print(f"\n=== REPLAY MODE: {replay_mode.upper()} ===")
        for win in hr["windows"]:
            wid = win["id"]
            df_use = us_q if win["economy"] == "US" else cn_q
            cols_use = us_cols if win["economy"] == "US" else cn_cols
            d_fn, wmeta = build_historical_shock_waveform(
                df_use,
                cols_use,
                win["start"],
                win["end"],
                t_final=hr["t_final"],
                mode=replay_mode,
                matched_peak_norm=hr["matched_peak_norm"],
                empirical_global_scale=hr["empirical_global_scale"],
            )
            print(
                f"  Window: {wid:22s} ({wmeta['actual_start'][:7]}..{wmeta['actual_end'][:7]}, Q={wmeta['n_quarters']}) | "
                f"rawPeak={wmeta['raw_peak_l2']:.2f}, appliedPeak={wmeta['applied_peak_l2']:.2f}, appliedRMS={wmeta['applied_rms_l2']:.2f}"
            )
            c_out = {}
            for cm in controllers:
                res = simulate_sync_ablation_variant(
                    base_cfg,
                    mode=cm,
                    uncert_fn=lambda st: default_uncertainty(st, 1.0),
                    disturb_fn=d_fn,
                    linear_pd_gain=tuple(ab["linear_pd_gain"]),
                )
                met = res["metrics"]
                # Also compute active-crisis window error norm [2.0, T-2.0] (excludes initial transient [0, 2.0])
                t_arr = res["t"]
                mask_act = (t_arr >= 2.0) & (t_arr <= hr["t_final"] - 2.0)
                e_norm = np.linalg.norm(res["E"], axis=1)
                d_norm = np.linalg.norm(res["DIST_ACT"], axis=1)
                met["crisis_window_rmse_e"] = round(float(np.sqrt(np.mean(e_norm[mask_act] ** 2))), 5)
                met["crisis_window_max_e"] = round(float(np.max(e_norm[mask_act])), 5)
                c_out[cm] = met
                if cm in ("C1_Tuned_Linear_PD", "C5_V1_Dynamic_ET_ASMC"):
                    traj_save["t"] = t_arr
                    traj_save[f"{replay_mode}_{wid}_d_norm"] = d_norm
                    traj_save[f"{replay_mode}_{wid}_{cm}_e_norm"] = e_norm
                    if cm == "C5_V1_Dynamic_ET_ASMC":
                        traj_save[f"{replay_mode}_{wid}_{cm}_trig"] = res["trigger_times"]
                print(
                    f"    {cm:22s} | crisisRMSE={met['crisis_window_rmse_e']:.4f} | crisisMax={met['crisis_window_max_e']:.4f} | "
                    f"trig={met['n_triggers']:4d} ({met['update_saving_pct']:6.2f}%) | minIET/dt={met['min_iet_over_dt']:5.1f} | V<=Venv={met.get('lyapunov_envelope_holds')}"
                )
            results[replay_mode][wid] = {"label": win["label"], "economy": win["economy"], "waveform": wmeta, "controllers": c_out}

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P5-02",
        "runtime_seconds": elapsed,
        "system": sys_p,
        "harmonized_columns": {"US": us_cols, "CN": cn_cols},
        "replays": results,
    }
    json_path = os.path.join(ROOT, "results", "exp05_phase5_historical_replays.json")
    npz_path = os.path.join(ROOT, "results", "exp05_phase5_historical_replays_traj.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **traj_save)
    print(f"\nCOMPLETED EXP-P5-02 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
