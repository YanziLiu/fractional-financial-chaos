"""Phase 2 (Sections 2.2 & 2.3): Full Numerical Dynamics, Multi-Diagnostic Chaos Classification,
Multistability/Basins, Transient Chaos, and PECE/GL/Short-Memory Reliability Audit.

Reads configuration from configs/exp02_phase2_dynamics.json, executes all suites with zero
shortcuts, and saves machine-readable JSON + compressed NPZ arrays for zero-hardcoded plotting.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.financial_dynamics import (
    equilibria,
    equilibrium_stability_summary,
    simulate_autonomous_pece,
    simulate_autonomous_gl,
    fractional_lyapunov_spectrum_pece,
    twin_trajectory_lle_check,
    gottwald_melbourne_01_test,
    extract_poincare_crossings,
    extract_local_maxima,
    classify_trajectory_regime,
)


def adaptive_01_stride(dt: float, X_tail: np.ndarray) -> int:
    """Choose an oversampling-safe stride (~8-12 samples per oscillation cycle) for 0-1 test."""
    maxima = extract_local_maxima(X_tail[:, 0])
    if len(maxima) >= 5:
        avg_steps_per_peak = len(X_tail) / max(len(maxima), 1)
        stride = max(1, int(round(avg_steps_per_peak / 8.0)))
        return min(stride, max(1, len(X_tail) // 120))
    return max(1, int(round(0.25 / dt)))


def run_1d_a_scan(cfg: dict) -> tuple:
    """Section 2.2A: 1D bifurcation + Benettin-QR LE spectrum + 0-1 test vs saving a."""
    sc = cfg["scan_1d_a"]
    b, c, alpha = sc["b"], sc["c"], sc["alpha"]
    dt = sc["dt"]
    t_tr, t_ev = sc["t_transient"], sc["t_eval"]
    qr_k = sc["qr_interval_steps"]
    x0 = np.array(sc["x0"], dtype=float)

    # Dense non-uniform grid covering low-a re-entrance, chaotic core, and high-a pitchfork
    a_grid = np.unique(np.round(np.concatenate([
        np.linspace(0.0, 2.4, 15, endpoint=False),
        np.linspace(2.4, 6.0, 25, endpoint=False),
        np.linspace(6.0, 8.4, 13, endpoint=False),
        np.linspace(8.4, 9.05, 14, endpoint=False),
        np.linspace(9.05, 9.5, 5),
    ]), 4))

    rows = []
    bif_a = []
    bif_xmax = []
    for av in a_grid:
        st = equilibrium_stability_summary(float(av), b, c, alpha)
        t_arr, X, ok = simulate_autonomous_pece(float(av), b, c, alpha, x0, dt, t_tr + t_ev)
        if not ok:
            rows.append({"a": float(av), "bounded": False, "sys_alpha_c": st["sys_alpha_c"]})
            continue
        n_tr = int(round(t_tr / dt))
        X_tail = X[n_tr:]
        le_info = fractional_lyapunov_spectrum_pece(
            float(av), b, c, alpha, x0, dt=dt, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=qr_k, X_precomputed=X
        )
        stride = adaptive_01_stride(dt, X_tail)
        k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=stride, n_c=35, seed=cfg["seed"])
        cls = classify_trajectory_regime(X_tail, le_info["lle"], k01, float(av), b, c)
        maxima = extract_local_maxima(X_tail[:, 0])
        if len(maxima) == 0:
            maxima = np.array([float(X_tail[-1, 0])])
        # Cap stored maxima per point at 50 for clean plotting
        if len(maxima) > 50:
            maxima = maxima[-50:]
        for mv in maxima:
            bif_a.append(float(av))
            bif_xmax.append(float(mv))
        rows.append({
            "a": float(av),
            "bounded": True,
            "sys_alpha_c": round(st["sys_alpha_c"], 5),
            "Epm_alpha_c": round(st["Epm_alpha_c"], 5) if st["Epm_alpha_c"] is not None else None,
            "E0_alpha_c": round(st["E0_alpha_c"], 5),
            "lyapunov_exponents": le_info["lyapunov_exponents"],
            "lle": le_info["lle"],
            "kaplan_yorke_dim": le_info["kaplan_yorke_dim"],
            "k01": round(k01, 4),
            "k01_stride": stride,
            "regime_code": cls["regime_code"],
            "regime_label": cls["regime_label"],
            "amp_x": cls["amp_x"],
        })
    return rows, np.array(bif_a, dtype=float), np.array(bif_xmax, dtype=float)


def run_1d_alpha_scan(cfg: dict) -> tuple:
    """Section 2.2B: 1D bifurcation + Benettin-QR LE spectrum + 0-1 test vs fractional order alpha.

    Tests BOTH standard x0=[0.5, 2.0, -0.5] AND Chen (2008)-style distant x0=[2.0, 3.0, 2.0]
    to check for subcritical chaos below Matignon alpha_c(3.0, 0.1, 1.0) = 0.8436!
    """
    sc = cfg["scan_1d_alpha"]
    a, b, c = sc["a"], sc["b"], sc["c"]
    dt = sc["dt"]
    t_tr, t_ev = sc["t_transient"], sc["t_eval"]
    qr_k = sc["qr_interval_steps"]
    x0 = np.array(sc["x0"], dtype=float)
    x0_far = np.array([2.0, 3.0, 2.0], dtype=float)

    alpha_grid = np.unique(np.round(np.concatenate([
        np.linspace(0.68, 0.78, 7, endpoint=False),
        np.linspace(0.78, 0.90, 21, endpoint=False),
        np.linspace(0.90, 1.00, 11),
    ]), 4))

    rows = []
    bif_al = []
    bif_xmax = []
    for al in alpha_grid:
        st = equilibrium_stability_summary(a, b, c, float(al))
        t_arr, X, ok = simulate_autonomous_pece(a, b, c, float(al), x0, dt, t_tr + t_ev)
        # Also test distant IC to detect subcritical coexistence below alpha_c
        _, X_far, ok_far = simulate_autonomous_pece(a, b, c, float(al), x0_far, dt, t_tr + t_ev)
        if not ok:
            rows.append({"alpha": float(al), "bounded": False})
            continue
        n_tr = int(round(t_tr / dt))
        X_tail = X[n_tr:]
        amp_far = float(np.ptp(X_far[n_tr:, 0])) if ok_far else float("nan")
        le_info = fractional_lyapunov_spectrum_pece(
            a, b, c, float(al), x0, dt=dt, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=qr_k, X_precomputed=X
        )
        stride = adaptive_01_stride(dt, X_tail)
        k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=stride, n_c=35, seed=cfg["seed"])
        cls = classify_trajectory_regime(X_tail, le_info["lle"], k01, a, b, c)
        maxima = extract_local_maxima(X_tail[:, 0])
        if len(maxima) == 0:
            maxima = np.array([float(X_tail[-1, 0])])
        if len(maxima) > 50:
            maxima = maxima[-50:]
        for mv in maxima:
            bif_al.append(float(al))
            bif_xmax.append(float(mv))
        rows.append({
            "alpha": float(al),
            "bounded": True,
            "Epm_alpha_c": round(st["Epm_alpha_c"], 5),
            "Epm_stable": st["Epm_stable"],
            "lyapunov_exponents": le_info["lyapunov_exponents"],
            "lle": le_info["lle"],
            "kaplan_yorke_dim": le_info["kaplan_yorke_dim"],
            "k01": round(k01, 4),
            "regime_code": cls["regime_code"],
            "regime_label": cls["regime_label"],
            "amp_x": cls["amp_x"],
            "amp_x_distant_ic": round(amp_far, 5),
        })
    return rows, np.array(bif_al, dtype=float), np.array(bif_xmax, dtype=float)


def run_noncanonical_bc_verifications(cfg: dict) -> dict:
    """Test analytical (b, c) predictions numerically on Region R2b (c=1.2) and Region R4 (c=0.6)."""
    dt = 0.02
    t_tr, t_ev = 80.0, 100.0
    x0 = np.array([0.5, 2.0, -0.5], dtype=float)
    out = {}

    # Slice 1: Region R2b (b=0.1, c=1.2) at alpha=0.893 (strictly inside re-entrant window [0.8881, 0.8994])
    r2b_a = [0.2, 1.5, 3.0, 5.0, 6.4, 7.5, 8.5, 9.3]
    r2b_rows = []
    for av in r2b_a:
        st = equilibrium_stability_summary(av, 0.1, 1.2, 0.893)
        _, X, ok = simulate_autonomous_pece(av, 0.1, 1.2, 0.893, x0, dt, t_tr + t_ev)
        X_tail = X[int(round(t_tr / dt)) :] if ok else np.zeros((10, 3))
        le = fractional_lyapunov_spectrum_pece(av, 0.1, 1.2, 0.893, x0, dt=dt, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=25, X_precomputed=X)
        k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=adaptive_01_stride(dt, X_tail), n_c=30, seed=cfg["seed"]) if ok else 0.0
        cls = classify_trajectory_regime(X_tail, le["lle"], k01, av, 0.1, 1.2) if ok else {"regime_label": "Unbounded", "amp_x": float("nan")}
        r2b_rows.append({
            "a": av, "sys_alpha_c": round(st["sys_alpha_c"], 5), "eq_stable": st["any_eq_stable"],
            "lle": le["lle"], "k01": round(k01, 4), "amp_x": cls["amp_x"], "regime": cls["regime_label"],
        })
    out["R2b_b01_c12_alpha0893"] = r2b_rows

    # Slice 2: Region R4 (b=0.1, c=0.6) at alpha=0.65 (pitchfork-straddling instability well: a_pf=8.333, a_hopf0=9.400!)
    r4_a = [0.5, 3.0, 6.0, 7.8, 8.5, 9.0, 9.6]
    r4_rows = []
    for av in r4_a:
        st = equilibrium_stability_summary(av, 0.1, 0.6, 0.65)
        _, X, ok = simulate_autonomous_pece(av, 0.1, 0.6, 0.65, x0, dt, t_tr + t_ev)
        X_tail = X[int(round(t_tr / dt)) :] if ok else np.zeros((10, 3))
        le = fractional_lyapunov_spectrum_pece(av, 0.1, 0.6, 0.65, x0, dt=dt, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=25, X_precomputed=X)
        k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=adaptive_01_stride(dt, X_tail), n_c=30, seed=cfg["seed"]) if ok else 0.0
        cls = classify_trajectory_regime(X_tail, le["lle"], k01, av, 0.1, 0.6) if ok else {"regime_label": "Unbounded", "amp_x": float("nan")}
        r4_rows.append({
            "a": av, "sys_alpha_c": round(st["sys_alpha_c"], 5), "eq_stable": st["any_eq_stable"],
            "lle": le["lle"], "k01": round(k01, 4), "amp_x": cls["amp_x"], "regime": cls["regime_label"],
        })
    out["R4_b01_c06_alpha065"] = r4_rows
    return out


def run_2d_phase_diagram(cfg: dict) -> tuple:
    """Section 2.2C: 2D (a, alpha) multi-diagnostic phase diagram at canonical (b=0.1, c=1.0)."""
    pd = cfg["phase_diagram_2d"]
    b, c = pd["b"], pd["c"]
    a_vals = np.linspace(pd["a_min"], pd["a_max"], pd["a_grid_count"])
    al_vals = np.linspace(pd["alpha_min"], pd["alpha_max"], pd["alpha_grid_count"])
    dt = pd["dt"]
    t_tr, t_ev = pd["t_transient"], pd["t_eval"]
    qr_k = pd["qr_interval_steps"]
    x0 = np.array(pd["x0"], dtype=float)
    n_tr = int(round(t_tr / dt))

    reg_grid = np.zeros((len(al_vals), len(a_vals)), dtype=int)
    lle_grid = np.full((len(al_vals), len(a_vals)), np.nan)
    k01_grid = np.full((len(al_vals), len(a_vals)), np.nan)
    amp_grid = np.full((len(al_vals), len(a_vals)), np.nan)

    counts = {}
    subcritical_osc_points = []
    for ial, al in enumerate(al_vals):
        for ia, av in enumerate(a_vals):
            t_arr, X, ok = simulate_autonomous_pece(float(av), b, c, float(al), x0, dt, t_tr + t_ev)
            if not ok:
                reg_grid[ial, ia] = -1
                counts["Unbounded"] = counts.get("Unbounded", 0) + 1
                continue
            X_tail = X[n_tr:]
            le = fractional_lyapunov_spectrum_pece(
                float(av), b, c, float(al), x0, dt=dt, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=qr_k, X_precomputed=X
            )
            stride = adaptive_01_stride(dt, X_tail)
            k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=stride, n_c=25, seed=cfg["seed"])
            cls = classify_trajectory_regime(X_tail, le["lle"], k01, float(av), b, c)
            reg_grid[ial, ia] = cls["regime_code"]
            lle_grid[ial, ia] = le["lle"]
            k01_grid[ial, ia] = k01
            amp_grid[ial, ia] = cls["amp_x"]
            counts[cls["regime_label"]] = counts.get(cls["regime_label"], 0) + 1

            st = equilibrium_stability_summary(float(av), b, c, float(al))
            if st["any_eq_stable"] and cls["regime_code"] in (2, 3, 4):
                subcritical_osc_points.append({
                    "a": round(float(av), 3), "alpha": round(float(al), 4),
                    "sys_alpha_c": round(st["sys_alpha_c"], 4),
                    "regime": cls["regime_label"], "lle": le["lle"], "amp_x": cls["amp_x"],
                })

    summary = {
        "grid_shape": [len(al_vals), len(a_vals)],
        "regime_counts": counts,
        "subcritical_oscillation_points_count": len(subcritical_osc_points),
        "subcritical_examples": subcritical_osc_points[:12],
    }
    arrays = {
        "pd_a_vals": a_vals,
        "pd_alpha_vals": al_vals,
        "pd_regime": reg_grid,
        "pd_lle": lle_grid,
        "pd_k01": k01_grid,
        "pd_amp": amp_grid,
    }
    return summary, arrays


def run_attractors_poincare_and_01_stride_test(cfg: dict) -> tuple:
    """Section 2.2D: Benchmark phase portraits, Poincare sections, and 0-1 test stride sensitivity."""
    b, c = 0.1, 1.0
    dt = 0.015
    t_tr, t_ev = 80.0, 180.0
    n_tr = int(round(t_tr / dt))
    x0 = np.array([0.5, 2.0, -0.5], dtype=float)

    cases = [
        {"key": "stable_Epm", "label": "Stable E+ (a=0.5, alpha=0.85)", "a": 0.5, "alpha": 0.85},
        {"key": "periodic_window", "label": "Asymp. Periodic (a=4.5, alpha=0.85)", "a": 4.5, "alpha": 0.85},
        {"key": "chaos_a3_al085", "label": "Chaotic Attractor (a=3.0, alpha=0.85)", "a": 3.0, "alpha": 0.85},
        {"key": "chaos_a3_al095", "label": "Developed Chaos (a=3.0, alpha=0.95)", "a": 3.0, "alpha": 0.95},
    ]

    summary = {}
    arrays = {}
    for cs in cases:
        t_arr, X, ok = simulate_autonomous_pece(cs["a"], b, c, cs["alpha"], x0, dt, t_tr + t_ev)
        X_tail = X[n_tr:]
        le = fractional_lyapunov_spectrum_pece(
            cs["a"], b, c, cs["alpha"], x0, dt=0.02, t_transient=80.0, t_eval=160.0, qr_interval_steps=25
        )
        y_sec = cs["a"] + 1.0 / c  # Exact equilibrium plane y = y*
        poinc = extract_poincare_crossings(X_tail, plane_axis=1, plane_val=y_sec, direction=1)
        # Explicit 0-1 test stride sensitivity (Gottwald-Melbourne continuous-flow oversampling test!)
        stride_audit = {}
        for st_val in [1, 4, 10, 20, 40]:
            stride_audit[f"stride_{st_val}"] = round(
                gottwald_melbourne_01_test(X_tail[:, 0], subsample=st_val, n_c=40, seed=cfg["seed"]), 4
            )
        poinc_k01 = (
            round(gottwald_melbourne_01_test(poinc[:, 0], subsample=1, n_c=40, seed=cfg["seed"]), 4)
            if len(poinc) >= 80
            else None
        )
        summary[cs["key"]] = {
            "label": cs["label"],
            "a": cs["a"],
            "alpha": cs["alpha"],
            "lyapunov_exponents": le["lyapunov_exponents"],
            "kaplan_yorke_dim": le["kaplan_yorke_dim"],
            "n_poincare_crossings": int(len(poinc)),
            "y_section_plane": round(y_sec, 4),
            "k01_stride_sensitivity": stride_audit,
            "k01_on_poincare_section": poinc_k01,
            "amp_x": round(float(np.ptp(X_tail[:, 0])), 5),
        }
        arrays[f"att_{cs['key']}_X"] = X_tail[::2]
        arrays[f"att_{cs['key']}_poinc"] = poinc
    return summary, arrays


def run_multistability_and_transient_chaos(cfg: dict) -> tuple:
    """Section 2.2E: Basins of attraction (Z2 coexistence & subcritical boundary) + long-horizon transient chaos."""
    b, c = 0.1, 1.0
    dt = 0.025

    # 1. Basin of attraction 2D slice (x0, y0) at z0 = 0 for TWO regimes:
    #    (i)  Bistable equilibrium regime (a=0.5, alpha=0.85 -> E+ vs E- symmetric basins!)
    #    (ii) Chaotic / asymmetric-wing regime (a=3.0, alpha=0.85 -> checks if Z2 coexisting attractors or merged double-scroll!)
    x0_grid = np.linspace(-2.4, 2.4, 21)
    y0_grid = np.linspace(0.5, 6.5, 21)

    basin_results = {}
    basin_arrays = {"basin_x0": x0_grid, "basin_y0": y0_grid}
    basin_specs = [
        ("bistable_a05_al085", 0.5, 0.85, 110.0),
        ("boundary_a30_al082", 3.0, 0.82, 120.0),
        ("active_a30_al085", 3.0, 0.85, 110.0),
    ]
    for key, av, al, t_end in basin_specs:
        eqs = equilibria(av, b, c)
        ep, em, e0 = eqs["E_plus"], eqs["E_minus"], eqs["E0"]
        code_map = np.zeros((len(y0_grid), len(x0_grid)), dtype=int)
        # Codes: 1=E+, -1=E-, 2=Osc/Chaos right-wing (mean x>0.15), -2=Osc/Chaos left-wing (mean x<-0.15), 3=Symmetric double-scroll osc/chaos
        counts = {}
        for iy, yv in enumerate(y0_grid):
            for ix, xv in enumerate(x0_grid):
                _, X, ok = simulate_autonomous_pece(av, b, c, al, np.array([xv, yv, 0.0]), dt, t_end)
                if not ok:
                    code, lbl = -9, "Unbounded"
                else:
                    tail = X[int(0.65 * len(X)) :]
                    amp = float(np.ptp(tail[:, 0]))
                    mean_pt = np.mean(tail, axis=0)
                    if amp < 0.04:
                        dp = float(np.linalg.norm(mean_pt - ep))
                        dm = float(np.linalg.norm(mean_pt - em))
                        if dp < dm and dp < 0.15:
                            code, lbl = 1, "FixedPoint_E+"
                        elif dm < 0.15:
                            code, lbl = -1, "FixedPoint_E-"
                        else:
                            code, lbl = 0, "SlowDecay"
                    else:
                        if float(np.min(tail[:, 0])) < -0.05 and float(np.max(tail[:, 0])) > 0.05:
                            code, lbl = 3, "DoubleScroll_OscChaos"
                        elif mean_pt[0] > 0.0:
                            code, lbl = 2, "RightWing_OscChaos"
                        else:
                            code, lbl = -2, "LeftWing_OscChaos"
                code_map[iy, ix] = code
                counts[lbl] = counts.get(lbl, 0) + 1
        basin_results[key] = {"a": av, "alpha": al, "t_end": t_end, "basin_counts": counts}
        basin_arrays[f"basin_{key}"] = code_map

    # 2. Long-horizon transient chaos vs asymptotic dynamics check (T = 450s!)
    #    Explicitly tests sub-Matignon long-lived transient chaos vs true sustained chaos!
    transient_probes = [
        {"name": "Sub-Matignon transient (a=0.2, c=1.0, al=0.85, ac=0.8571)", "a": 0.2, "c": 1.0, "alpha": 0.85, "x0": [0.5, 2.0, -0.5]},
        {"name": "Near lower boundary (a=1.0, c=1.0, al=0.85, ac=0.8537)", "a": 1.0, "c": 1.0, "alpha": 0.85, "x0": [0.5, 2.0, -0.5]},
        {"name": "Sub-Matignon R2b check (a=0.2, c=1.2, al=0.893, ac=0.8990)", "a": 0.2, "c": 1.2, "alpha": 0.893, "x0": [0.5, 2.0, -0.5]},
        {"name": "Sub-Matignon check (a=3.0, c=1.0, al=0.83, ac=0.8436)", "a": 3.0, "c": 1.0, "alpha": 0.83, "x0": [2.0, 3.0, 2.0]},
        {"name": "Just above Matignon (a=3.0, c=1.0, al=0.85, ac=0.8436)", "a": 3.0, "c": 1.0, "alpha": 0.85, "x0": [0.5, 2.0, -0.5]},
        {"name": "Near upper re-entrance (a=8.95, c=1.0, al=0.85, ac=0.7859)", "a": 8.95, "c": 1.0, "alpha": 0.85, "x0": [0.2, 9.8, -0.2]},
    ]
    transient_rows = []
    dt_long = 0.025
    t_long = 450.0
    for pr in transient_probes:
        t_arr, X, ok = simulate_autonomous_pece(pr["a"], b, pr["c"], pr["alpha"], np.array(pr["x0"]), dt_long, t_long)
        w1 = X[(t_arr >= 60.0) & (t_arr <= 120.0), 0]
        w2 = X[(t_arr >= 180.0) & (t_arr <= 260.0), 0]
        w3 = X[(t_arr >= 340.0) & (t_arr <= 450.0), 0]
        transient_rows.append({
            "name": pr["name"],
            "a": pr["a"],
            "c": pr["c"],
            "alpha": pr["alpha"],
            "amp_60_120": round(float(np.ptp(w1)), 5),
            "amp_180_260": round(float(np.ptp(w2)), 5),
            "amp_340_450": round(float(np.ptp(w3)), 5),
            "ratio_late_to_early": round(float(np.ptp(w3) / max(np.ptp(w1), 1e-9)), 4),
        })
        if pr["c"] == 1.0 and pr["a"] in (0.2, 1.0, 3.0):
            tag = f"trans_a{int(round(pr['a']*10))}_al{int(round(pr['alpha']*100))}"
            basin_arrays[f"{tag}_t"] = t_arr[::4]
            basin_arrays[f"{tag}_x"] = X[::4, 0]

    return {"basins": basin_results, "long_horizon_transient_audit": transient_rows}, basin_arrays


def run_numerical_reliability_audit(cfg: dict) -> dict:
    """Section 2.3: Step-size convergence, horizon convergence, PECE vs GL cross-check, & short-memory truncation."""
    b, c = 0.1, 1.0
    x0 = np.array([0.5, 2.0, -0.5], dtype=float)
    ra = cfg["reliability_audit"]

    # 1. Step-size convergence on chaotic regime (a=3.0, alpha=0.90)
    dt_rows = []
    for dt_val in ra["dt_levels"]:
        t_tr, t_ev = 70.0, 120.0
        _, X, ok = simulate_autonomous_pece(3.0, b, c, 0.90, x0, dt_val, t_tr + t_ev)
        X_tail = X[int(round(t_tr / dt_val)) :]
        qr_k = max(5, int(round(0.5 / dt_val)))
        le = fractional_lyapunov_spectrum_pece(3.0, b, c, 0.90, x0, dt=dt_val, t_transient=t_tr, t_eval=t_ev, qr_interval_steps=qr_k, X_precomputed=X)
        k01 = gottwald_melbourne_01_test(X_tail[:, 0], subsample=adaptive_01_stride(dt_val, X_tail), n_c=35, seed=cfg["seed"])
        dt_rows.append({
            "dt": dt_val,
            "lyapunov_exponents": le["lyapunov_exponents"],
            "lle": le["lle"],
            "kaplan_yorke_dim": le["kaplan_yorke_dim"],
            "k01": round(k01, 4),
            "amp_x": round(float(np.ptp(X_tail[:, 0])), 5),
        })

    # 2. Integration-horizon convergence at (a=3.0, alpha=0.90, dt=0.02)
    horizon_rows = []
    for t_ev in ra["horizon_levels"]:
        le = fractional_lyapunov_spectrum_pece(3.0, b, c, 0.90, x0, dt=0.02, t_transient=80.0, t_eval=t_ev, qr_interval_steps=25)
        horizon_rows.append({
            "t_eval": t_ev,
            "lyapunov_exponents": le["lyapunov_exponents"],
            "lle": le["lle"],
            "kaplan_yorke_dim": le["kaplan_yorke_dim"],
        })

    # 3. Independent PECE vs Full-History GL cross-check across 6 regimes
    cross_specs = [
        ("Stable E+ (a=0.5, al=0.85)", 0.5, 0.85),
        ("Sub-Matignon (a=3.0, al=0.80)", 3.0, 0.80),
        ("Chaos onset (a=3.0, al=0.85)", 3.0, 0.85),
        ("Developed chaos (a=3.0, al=0.90)", 3.0, 0.90),
        ("Periodic window (a=4.5, al=0.85)", 4.5, 0.85),
        ("Stable E0 (a=9.3, al=0.85)", 9.3, 0.85),
    ]
    pece_vs_gl_rows = []
    dt_x = 0.015
    t_tr_x, t_ev_x = 70.0, 90.0
    n_tr_x = int(round(t_tr_x / dt_x))
    for lbl, av, al in cross_specs:
        _, Xp, _ = simulate_autonomous_pece(av, b, c, al, x0, dt_x, t_tr_x + t_ev_x)
        _, Xg, _ = simulate_autonomous_gl(av, b, c, al, x0, dt_x, t_tr_x + t_ev_x, memory_steps=None)
        Xp_t, Xg_t = Xp[n_tr_x:], Xg[n_tr_x:]
        kp = gottwald_melbourne_01_test(Xp_t[:, 0], subsample=adaptive_01_stride(dt_x, Xp_t), n_c=35, seed=cfg["seed"])
        kg = gottwald_melbourne_01_test(Xg_t[:, 0], subsample=adaptive_01_stride(dt_x, Xg_t), n_c=35, seed=cfg["seed"])
        tw_p = twin_trajectory_lle_check(av, b, c, al, x0, dt=dt_x, t_transient=t_tr_x, t_window=35.0, solver="pece")
        tw_g = twin_trajectory_lle_check(av, b, c, al, x0, dt=dt_x, t_transient=t_tr_x, t_window=35.0, solver="gl")
        cls_p = classify_trajectory_regime(Xp_t, tw_p["twin_lle_est"], kp, av, b, c)
        cls_g = classify_trajectory_regime(Xg_t, tw_g["twin_lle_est"], kg, av, b, c)
        pece_vs_gl_rows.append({
            "case": lbl, "a": av, "alpha": al,
            "pece_amp_x": round(float(np.ptp(Xp_t[:, 0])), 5),
            "gl_amp_x": round(float(np.ptp(Xg_t[:, 0])), 5),
            "pece_k01": round(kp, 4),
            "gl_k01": round(kg, 4),
            "pece_twin_lle": tw_p["twin_lle_est"],
            "gl_twin_lle": tw_g["twin_lle_est"],
            "pece_regime": cls_p["regime_label"],
            "gl_regime": cls_g["regime_label"],
            "qualitative_match": bool(cls_p["regime_label"] == cls_g["regime_label"]),
        })

    # 4. Short-Memory GL Truncation Audit (Coccolo & Sanjuan 2026 effect)
    #    Compare T_mem in {1s, 3s, 8s, 20s, Full} at TWO sensitive points:
    #      (a) Sub-Matignon stable point (a=3.0, alpha=0.80 < 0.8436) -> does short-memory induce SPURIOUS oscillation/chaos?!
    #      (b) Chaotic regime (a=3.0, alpha=0.88 > 0.8436) -> does short-memory distort attractor amplitude/K01?!
    sm_rows = []
    dt_sm = 0.02
    t_tr_sm, t_ev_sm = 80.0, 100.0
    n_tr_sm = int(round(t_tr_sm / dt_sm))
    for reg_name, av, al in [
        ("Sub-Matignon stable (a=3.0, al=0.80, ac=0.8436)", 3.0, 0.80),
        ("Chaotic regime (a=3.0, al=0.88, ac=0.8436)", 3.0, 0.88),
    ]:
        for t_mem in ra["short_memory_windows_sec"]:
            m_steps = None if t_mem is None else int(round(t_mem / dt_sm))
            _, Xm, ok = simulate_autonomous_gl(av, b, c, al, x0, dt_sm, t_tr_sm + t_ev_sm, memory_steps=m_steps)
            if not ok:
                sm_rows.append({"regime": reg_name, "a": av, "alpha": al, "T_mem_sec": t_mem, "bounded": False})
                continue
            Xm_t = Xm[n_tr_sm:]
            km = gottwald_melbourne_01_test(Xm_t[:, 0], subsample=adaptive_01_stride(dt_sm, Xm_t), n_c=35, seed=cfg["seed"])
            sm_rows.append({
                "regime": reg_name,
                "a": av,
                "alpha": al,
                "T_mem_sec": t_mem if t_mem is not None else "Full",
                "memory_steps": m_steps if m_steps is not None else "Full",
                "bounded": True,
                "amp_x": round(float(np.ptp(Xm_t[:, 0])), 5),
                "mean_y": round(float(np.mean(Xm_t[:, 1])), 5),
                "k01": round(km, 4),
            })

    return {
        "step_size_convergence_a3_al090": dt_rows,
        "horizon_convergence_a3_al090": horizon_rows,
        "pece_vs_full_gl_crosscheck": pece_vs_gl_rows,
        "short_memory_gl_truncation_audit": sm_rows,
    }


def main():
    t0 = time.time()
    cfg_path = os.path.join(ROOT, "configs", "exp02_phase2_dynamics.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print("=" * 78)
    print("PHASE 2 (SECTIONS 2.2 & 2.3): NUMERICAL DYNAMICS & RELIABILITY SUITE")
    print("=" * 78)

    print("\n[1/6] Running 1D saving-rate scan a in [0, 9.5] (b=0.1, c=1.0, alpha=0.85)...")
    t1 = time.time()
    scan_a_rows, bif_a, bif_a_xmax = run_1d_a_scan(cfg)
    chaos_a = [r["a"] for r in scan_a_rows if r.get("regime_label") == "Chaos"]
    print(f"  Done in {time.time()-t1:.1f}s | {len(scan_a_rows)} points | Chaos count={len(chaos_a)} | range={chaos_a[:3]}..{chaos_a[-3:] if chaos_a else []}")

    print("\n[2/6] Running 1D fractional-order scan alpha in [0.68, 1.00] (a=3.0, b=0.1, c=1.0)...")
    t2 = time.time()
    scan_al_rows, bif_al, bif_al_xmax = run_1d_alpha_scan(cfg)
    chaos_al = [r["alpha"] for r in scan_al_rows if r.get("regime_label") == "Chaos"]
    print(f"  Done in {time.time()-t2:.1f}s | {len(scan_al_rows)} points | Lowest chaos alpha={min(chaos_al) if chaos_al else None}, count={len(chaos_al)}")

    print("\n[3/6] Verifying non-canonical (b, c) analytical predictions (Regions R2b & R4)...")
    t3 = time.time()
    noncanon = run_noncanonical_bc_verifications(cfg)
    print(f"  Done in {time.time()-t3:.1f}s")
    for k, rows in noncanon.items():
        print(f"  {k}:")
        for r in rows:
            print(f"    a={r['a']:4.1f} | ac={r['sys_alpha_c']:.4f} | eq_st={str(r['eq_stable']):5s} | LLE={r['lle']:+.4f} | K01={r['k01']:.3f} | amp={r['amp_x']:.3f} | {r['regime']}")

    print("\n[4/6] Running 2D (a, alpha) multi-diagnostic phase diagram (25x17 = 425 points)...")
    t4 = time.time()
    pd_summary, pd_arrays = run_2d_phase_diagram(cfg)
    print(f"  Done in {time.time()-t4:.1f}s | counts={pd_summary['regime_counts']} | subcritical={pd_summary['subcritical_oscillation_points_count']}")

    print("\n[5/6] Running phase portraits, Poincare sections, 0-1 stride audit, basins & transient chaos...")
    t5 = time.time()
    att_summary, att_arrays = run_attractors_poincare_and_01_stride_test(cfg)
    multi_summary, multi_arrays = run_multistability_and_transient_chaos(cfg)
    print(f"  Done in {time.time()-t5:.1f}s")
    print("  0-1 stride sensitivity:", json.dumps({k: v["k01_stride_sensitivity"] for k, v in att_summary.items()}))
    print("  Basin counts:", json.dumps({k: v["basin_counts"] for k, v in multi_summary["basins"].items()}))
    print("  Long-horizon transient audit:", json.dumps(multi_summary["long_horizon_transient_audit"], indent=2))

    print("\n[6/6] Running Section 2.3 numerical reliability & short-memory GL truncation audit...")
    t6 = time.time()
    rel_summary = run_numerical_reliability_audit(cfg)
    print(f"  Done in {time.time()-t6:.1f}s")
    print("  PECE vs Full-GL cross-check:")
    for r in rel_summary["pece_vs_full_gl_crosscheck"]:
        print(f"    {r['case']:34s} | PECE={r['pece_regime']:25s} (amp={r['pece_amp_x']:.3f}, K={r['pece_k01']:.3f}) | GL={r['gl_regime']:25s} (amp={r['gl_amp_x']:.3f}, K={r['gl_k01']:.3f}) | match={r['qualitative_match']}")
    print("  Short-memory GL truncation audit:")
    for r in rel_summary["short_memory_gl_truncation_audit"]:
        print(f"    {r['regime']} | T_mem={str(r['T_mem_sec']):>4s}s | amp_x={r.get('amp_x')} | K01={r.get('k01')}")

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": cfg["experiment_id"],
        "runtime_seconds": elapsed,
        "config": cfg,
        "scan_1d_a": scan_a_rows,
        "scan_1d_alpha": scan_al_rows,
        "noncanonical_bc_verification": noncanon,
        "phase_diagram_2d_summary": pd_summary,
        "benchmark_attractors_and_01_stride": att_summary,
        "multistability_and_transient_chaos": multi_summary,
        "numerical_reliability_audit": rel_summary,
    }
    json_path = os.path.join(ROOT, "results", "exp02_phase2_numerical.json")
    npz_path = os.path.join(ROOT, "results", "exp02_phase2_numerical_arrays.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(
        npz_path,
        bif_a=bif_a,
        bif_a_xmax=bif_a_xmax,
        bif_al=bif_al,
        bif_al_xmax=bif_al_xmax,
        **pd_arrays,
        **att_arrays,
        **multi_arrays,
    )
    print(f"\nCOMPLETED EXP-P2-02 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
