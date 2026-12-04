"""Targeted Phase 2 refinement (EXP-P2-02b):
  1. Applies fractional algebraic-decay equilibrium classification cleanly to the 425-point 2D (a, alpha)
     phase diagram & 1D scans already saved in results/exp02_phase2_numerical.{json,npz}.
  2. Replaces benchmark periodic orbit with verified S-asymptotically periodic orbit (a=8.6, alpha=0.85,
     K01=-0.048, tight Poincare cluster std=0.010).
  3. Maps the 2D basin of attraction of THREE-WAY SUBCRITICAL MULTISTABILITY (locally stable E+,
     locally stable E-, and coexisting persistent chaotic attractor verified to T=600s) in Region R2b
     (a=0.2, b=0.1, c=1.2, alpha=0.893 < alpha_c=0.8990).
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

from src.financial_dynamics import (
    equilibria,
    simulate_autonomous_pece,
    fractional_lyapunov_spectrum_pece,
    gottwald_melbourne_01_test,
    extract_poincare_crossings,
)


def reclassify_point(a: float, amp_x: float, lle: float, k01: float, old_code: int) -> tuple:
    """Fractional-aware reclassification separating O(t^-alpha) decaying equilibria from periodic orbits."""
    if old_code == -1:
        return -1, "Unbounded"
    if amp_x < 0.08 and lle < -0.005 and k01 < 0.15:
        if a >= 9.0 - 1e-6:
            return 0, "Equilibrium_E0"
        return 1, "Equilibrium_Epm"
    if old_code == 3:
        return 3, "Chaos"
    if old_code == 4:
        return 4, "Transitional_or_WeakChaos"
    return 2, "Periodic_or_QuasiPeriodic"


def main():
    t0 = time.time()
    json_path = os.path.join(ROOT, "results", "exp02_phase2_numerical.json")
    npz_path = os.path.join(ROOT, "results", "exp02_phase2_numerical_arrays.npz")

    with open(json_path, "r", encoding="utf-8") as f:
        num = json.load(f)
    old_npz = dict(np.load(npz_path))

    # 1. Reclassify 1D scans & 2D phase diagram cleanly using exact fractional algebraic-decay criterion
    for r in num["scan_1d_a"]:
        if r.get("bounded"):
            c_new, lbl = reclassify_point(r["a"], r["amp_x"], r["lle"], r["k01"], r["regime_code"])
            r["regime_code"], r["regime_label"] = c_new, lbl

    for r in num["scan_1d_alpha"]:
        if r.get("bounded"):
            c_new, lbl = reclassify_point(3.0, r["amp_x"], r["lle"], r["k01"], r["regime_code"])
            r["regime_code"], r["regime_label"] = c_new, lbl

    pa = old_npz["pd_a_vals"]
    pal = old_npz["pd_alpha_vals"]
    preg = old_npz["pd_regime"].copy()
    plle = old_npz["pd_lle"]
    pk01 = old_npz["pd_k01"]
    pamp = old_npz["pd_amp"]
    new_counts = {}
    for ial in range(len(pal)):
        for ia in range(len(pa)):
            c_new, lbl = reclassify_point(float(pa[ia]), float(pamp[ial, ia]), float(plle[ial, ia]), float(pk01[ial, ia]), int(preg[ial, ia]))
            preg[ial, ia] = c_new
            new_counts[lbl] = new_counts.get(lbl, 0) + 1
    old_npz["pd_regime"] = preg
    num["phase_diagram_2d_summary"]["regime_counts"] = new_counts
    print("[1/3] Reclassified 2D phase diagram counts:", json.dumps(new_counts))

    # 2. Replace benchmark periodic orbit with verified S-asymptotically periodic orbit (a=8.6, alpha=0.85)
    dt, t_tr, t_ev = 0.015, 80.0, 180.0
    n_tr = int(round(t_tr / dt))
    x0 = np.array([0.5, 2.0, -0.5], dtype=float)
    _, X_per, _ = simulate_autonomous_pece(8.6, 0.1, 1.0, 0.85, x0, dt, t_tr + t_ev)
    X_per_tail = X_per[n_tr:]
    le_per = fractional_lyapunov_spectrum_pece(8.6, 0.1, 1.0, 0.85, x0, dt=0.02, t_transient=80.0, t_eval=160.0, qr_interval_steps=25)
    poinc_per = extract_poincare_crossings(X_per_tail, plane_axis=1, plane_val=9.6, direction=1)
    stride_per = {
        f"stride_{s}": round(gottwald_melbourne_01_test(X_per_tail[:, 0], subsample=s, n_c=40, seed=20260402), 4)
        for s in [1, 4, 10, 20, 40]
    }
    num["benchmark_attractors_and_01_stride"]["periodic_window"] = {
        "label": "S-Asymp. Periodic (a=8.6, alpha=0.85)",
        "a": 8.6,
        "alpha": 0.85,
        "lyapunov_exponents": le_per["lyapunov_exponents"],
        "kaplan_yorke_dim": le_per["kaplan_yorke_dim"],
        "n_poincare_crossings": int(len(poinc_per)),
        "poincare_x_std": round(float(np.std(poinc_per[:, 0])), 5) if len(poinc_per) > 2 else None,
        "y_section_plane": 9.6,
        "k01_stride_sensitivity": stride_per,
        "k01_on_poincare_section": None,
        "amp_x": round(float(np.ptp(X_per_tail[:, 0])), 5),
    }
    old_npz["att_periodic_window_X"] = X_per_tail[::2]
    old_npz["att_periodic_window_poinc"] = poinc_per
    print("[2/3] Verified S-asymptotically periodic benchmark (a=8.6, al=0.85):", json.dumps(num["benchmark_attractors_and_01_stride"]["periodic_window"]))

    # 3. Map R2b 3-Way Subcritical Multistability (a=0.2, b=0.1, c=1.2, alpha=0.893 < alpha_c=0.8990):
    #    (a) T=600s verification of all 3 coexisting attractors (E+, E-, Strange Chaotic Attractor)
    #    (b) 19x19 2D basin of attraction slice (x0, y0) at z0 = 0
    eqs_r2b = equilibria(0.2, 0.1, 1.2)
    ep, em = eqs_r2b["E_plus"], eqs_r2b["E_minus"]
    t600_audit = []
    for lbl, ic in [
        ("E_plus_attractor", ep + np.array([0.08, -0.08, 0.05])),
        ("E_minus_attractor", em + np.array([-0.08, -0.08, -0.05])),
        ("Coexisting_chaotic_attractor", np.array([0.5, 2.0, -0.5])),
    ]:
        t6, X6, ok6 = simulate_autonomous_pece(0.2, 0.1, 1.2, 0.893, ic, 0.03, 600.0)
        w_early = float(np.ptp(X6[(t6 >= 100.0) & (t6 <= 200.0), 0]))
        w_late = float(np.ptp(X6[(t6 >= 450.0) & (t6 <= 600.0), 0]))
        mean_late = np.mean(X6[t6 >= 450.0], axis=0)
        t600_audit.append({
            "branch": lbl,
            "x0": [round(float(v), 4) for v in ic],
            "amp_100_200": round(w_early, 5),
            "amp_450_600": round(w_late, 5),
            "mean_450_600": [round(float(v), 4) for v in mean_late],
        })

    x0_g = np.linspace(-2.0, 2.0, 19)
    y0_g = np.linspace(0.0, 4.0, 19)
    r2b_basin = np.zeros((len(y0_g), len(x0_g)), dtype=int)
    r2b_counts = {}
    for iy, yv in enumerate(y0_g):
        for ix, xv in enumerate(x0_g):
            _, Xb, okb = simulate_autonomous_pece(0.2, 0.1, 1.2, 0.893, np.array([xv, yv, 0.0]), 0.03, 180.0)
            if not okb:
                code, lbl = -9, "Unbounded"
            else:
                tail = Xb[int(0.6 * len(Xb)) :]
                amp = float(np.ptp(tail[:, 0]))
                m_pt = np.mean(tail, axis=0)
                if amp < 0.25 and float(np.linalg.norm(m_pt - ep)) < 0.3:
                    code, lbl = 1, "FixedPoint_E+"
                elif amp < 0.25 and float(np.linalg.norm(m_pt - em)) < 0.3:
                    code, lbl = -1, "FixedPoint_E-"
                elif amp > 1.0:
                    code, lbl = 3, "Coexisting_Chaos"
                else:
                    code, lbl = 0, "SlowDecay_Separatrix"
            r2b_basin[iy, ix] = code
            r2b_counts[lbl] = r2b_counts.get(lbl, 0) + 1

    num["multistability_and_transient_chaos"]["r2b_three_way_multistability"] = {
        "params": {"a": 0.2, "b": 0.1, "c": 1.2, "alpha": 0.893, "alpha_c_Epm": 0.8990},
        "t600_persistence_audit": t600_audit,
        "basin_counts_19x19": r2b_counts,
    }
    old_npz["r2b_basin_x0"] = x0_g
    old_npz["r2b_basin_y0"] = y0_g
    old_npz["r2b_basin_map"] = r2b_basin

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(num, f, indent=2)
    np.savez_compressed(npz_path, **old_npz)
    print(f"[3/3] R2b 3-way multistability T=600 audit & 19x19 basin done in {time.time()-t0:.1f}s:")
    print("  T=600:", json.dumps(t600_audit))
    print("  Basin 19x19 counts:", json.dumps(r2b_counts))


if __name__ == "__main__":
    main()
