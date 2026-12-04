"""Phase 5 (EXP-P5-04): Independent Exploratory Study —
Stabilization to the True Positive-Rate Economic Equilibrium E+ & Region R2b Tipping Rescue.

Explicitly separated from the main drive-response synchronization task.
Includes:
  1. Three exact SymPy symbolic proofs (naive-shift non-equilibrium refutation, E+ shifted Caputo
     error dynamics & globally Mittag-Leffler stable (e2, e3) zero dynamics under u1-only
     control, and exact Kalman controllability determinant 2*x_star*(b - c)).
  2. Canonical chaotic regime (a=3.0, b=0.1, c=1.0, alpha=0.88): compares uncontrolled,
     single-input linear u1, single-input dynamic ET-ASMC (u1 only), and full 3-channel
     dynamic ET-ASMC under both disturbance-free recovery and persistent 3-channel shocks,
     with independent PECE vs. full-GL cross-verification.
  3. Region R2b multistable tipping rescue (a=0.2, b=0.1, c=1.2, alpha=0.893): tests
     rescuing a supercritical crisis shock Delta_0 = [1.2, 0, 0]^T from escaping into the
     29x persistent chaotic attractor back into E+'s basin of attraction!
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import sympy as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.phase5_control_suite import positive_equilibrium, simulate_equilibrium_stabilization


def run_sympy_equilibrium_proofs() -> dict:
    """Three exact symbolic proofs establishing E+ equilibrium stabilization structure."""
    a, b, c = sp.symbols("a b c", positive=True)
    x_star = sp.symbols("x_star", positive=True)
    e1, e2, e3 = sp.symbols("e1 e2 e3", real=True)

    # Proof 1: naive shift [0, a+1/c, 0] is NOT an equilibrium, whereas E+ IS exact equilibrium
    def f_vec(x, y, z):
        return sp.Matrix([z + (y - a) * x, 1 - b * y - x**2, -x - c * z])

    f_v0 = sp.simplify(f_vec(sp.Integer(0), a + 1 / c, sp.Integer(0)))
    y_star = a + 1 / c
    z_star = -x_star / c
    f_Eplus = sp.simplify(f_vec(x_star, y_star, z_star).subs(x_star**2, 1 - b * (a + 1 / c)))
    sym1_ok = bool(f_v0[1] != 0 and f_Eplus == sp.zeros(3, 1))

    # Proof 2: Exact shifted nonlinear error dynamics around E+ & (e2, e3) zero dynamics at e1=0
    # Substitute b*(a + 1/c) = 1 - x_star^2 cleanly without expanding x_star into a radical
    f_raw = sp.expand(f_vec(x_star + e1, y_star + e2, z_star + e3))
    f_shifted = sp.simplify(f_raw.subs(a, (1 - x_star**2) / b - 1 / c))
    expected_shifted = sp.Matrix([
        e3 + e1 / c + x_star * e2 + e1 * e2,
        -2 * x_star * e1 - b * e2 - e1**2,
        -e1 - c * e3,
    ])
    diff_shifted = sp.simplify(f_shifted - expected_shifted)
    zero_dyn = sp.simplify(f_shifted.subs(e1, 0)[1:, :])
    expected_zero = sp.Matrix([-b * e2, -c * e3])
    sym2_ok = bool(diff_shifted == sp.zeros(3, 1) and sp.simplify(zero_dyn - expected_zero) == sp.zeros(2, 1))

    # Proof 3: Linearized Jacobian at E+ and exact Kalman controllability det for single-input B=[1,0,0]^T
    J = f_shifted.jacobian([e1, e2, e3]).subs({e1: 0, e2: 0, e3: 0})
    B = sp.Matrix([1, 0, 0])
    C_mat = sp.Matrix.hstack(B, J * B, J * J * B)
    det_C = sp.factor(C_mat.det())
    sym3_ok = bool(sp.simplify(det_C - 2 * x_star * (b - c)) == 0)

    return {
        "sym_p5_1_v0_noneq_vs_Eplus_exact": sym1_ok,
        "v0_residual_f2": str(sp.simplify(f_v0[1])),
        "sym_p5_2_shifted_dynamics_and_stable_zero_dyn": sym2_ok,
        "zero_dynamics_at_e1_eq_0": [str(zero_dyn[0]), str(zero_dyn[1])],
        "sym_p5_3_single_input_controllability_det": sym3_ok,
        "kalman_det_u1_only": str(det_C),
    }


def persistent_3ch_disturbance(ti: float) -> np.ndarray:
    """Persistent moderate 3-channel macro disturbance testing unactuated zero-dynamics limits."""
    return np.array(
        [
            0.25 * np.sin(1.2 * ti),
            0.25 * np.cos(0.9 * ti),
            0.20 * np.sin(1.5 * ti),
        ],
        dtype=float,
    )


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 5 (EXP-P5-04): TRUE EQUILIBRIUM E+ STABILIZATION EXPLORATORY")
    print("=" * 78)

    with open(os.path.join(ROOT, "configs", "exp05_phase5_control.json"), encoding="utf-8") as f:
        cfg_all = json.load(f)

    sym_res = run_sympy_equilibrium_proofs()
    print("\n[1/4] SymPy Symbolic Verification (3/3):")
    for k, v in sym_res.items():
        print(f"  {k}: {v}")

    sys_can = cfg_all["canonical_chaotic_system"]
    sys_r2b = cfg_all["r2b_multistable_system"]
    eq_p = cfg_all["equilibrium_stabilization_exp05_04"]
    dt = float(eq_p["dt"])
    tf = float(eq_p["t_final"])

    E_can = positive_equilibrium(sys_can["a"], sys_can["b"], sys_can["c"])
    x_init_can = E_can + np.array([0.9, -1.2, 0.7], dtype=float)
    acts = ["uncontrolled", "single_u1_linear", "single_u1_dynamic_et", "full_3ch_dynamic_et"]

    traj_save = {}
    # [2/4] Canonical Chaotic Regime: Disturbance-Free & Persistent 3-Channel Disturbance
    can_results = {"disturbance_free": {}, "persistent_3ch_disturbance": {}}
    for d_key, d_fn in [
        ("disturbance_free", lambda ti: np.zeros(3, dtype=float)),
        ("persistent_3ch_disturbance", persistent_3ch_disturbance),
    ]:
        print(f"\n[2/4] Canonical Chaos Stabilization to E+={np.round(E_can, 4)} ({d_key}):")
        for act in acts:
            res = simulate_equilibrium_stabilization(
                a=sys_can["a"], b=sys_can["b"], c=sys_can["c"], alpha=sys_can["alpha"],
                x_init=x_init_can, dt=dt, t_final=tf, actuation=act, disturb_fn=d_fn, solver="pece",
            )
            met = res["metrics"]
            can_results[d_key][act] = met
            traj_save["t"] = res["t"]
            traj_save[f"can_{d_key}_{act}_E"] = res["E"]
            traj_save[f"can_{d_key}_{act}_U"] = res["U"]
            print(
                f"  {act:22s} | tailRMSE={met['tail_rmse_e']:.4f} (x1={met['tail_rmse_x1']:.4f}, x2={met['tail_rmse_x2']:.4f}, x3={met['tail_rmse_x3']:.4f}) | "
                f"trig={met['n_triggers']:4d} ({met['update_saving_pct']:6.2f}%) | minIET/dt={met['min_iet_over_dt']:5.1f} | eff={met['cum_control_effort']:5.2f}"
            )

    # [3/4] Independent PECE vs. Full-Memory GL Cross-Check on Canonical Stabilization
    print("\n[3/4] Independent PECE vs. Full-GL Cross-Check (Canonical Persistent Disturbance):")
    gl_eq_check = {}
    for act in ["single_u1_dynamic_et", "full_3ch_dynamic_et"]:
        rp = simulate_equilibrium_stabilization(
            a=sys_can["a"], b=sys_can["b"], c=sys_can["c"], alpha=sys_can["alpha"],
            x_init=x_init_can, dt=dt, t_final=tf, actuation=act, disturb_fn=persistent_3ch_disturbance, solver="pece",
        )
        rg = simulate_equilibrium_stabilization(
            a=sys_can["a"], b=sys_can["b"], c=sys_can["c"], alpha=sys_can["alpha"],
            x_init=x_init_can, dt=dt, t_final=tf, actuation=act, disturb_fn=persistent_3ch_disturbance, solver="gl",
        )
        diff_e = float(np.max(np.abs(np.linalg.norm(rp["E"], axis=1) - np.linalg.norm(rg["E"], axis=1))))
        gl_eq_check[act] = {
            "pece_tail_rmse": round(rp["metrics"]["tail_rmse_e"], 5),
            "gl_tail_rmse": round(rg["metrics"]["tail_rmse_e"], 5),
            "pece_triggers": rp["metrics"]["n_triggers"],
            "gl_triggers": rg["metrics"]["n_triggers"],
            "max_abs_err_diff": round(diff_e, 5),
        }
        print(f"  {act:22s} | PECE={rp['metrics']['tail_rmse_e']:.4f} vs GL={rg['metrics']['tail_rmse_e']:.4f} | maxDiff={diff_e:.4f}")

    # [4/4] Region R2b Multistable Tipping Rescue (a=0.2, b=0.1, c=1.2, alpha=0.893, shock=[1.2, 0, 0])
    E_r2b = positive_equilibrium(sys_r2b["a"], sys_r2b["b"], sys_r2b["c"])
    shock = np.asarray(eq_p["r2b_tipping_shock"], dtype=float)
    x_init_r2b = E_r2b + shock
    print(f"\n[4/4] Region R2b Multistable Crisis-Tipping Rescue (E+={np.round(E_r2b, 4)}, shock={shock.tolist()}):")
    r2b_results = {}
    for act in acts:
        res = simulate_equilibrium_stabilization(
            a=sys_r2b["a"], b=sys_r2b["b"], c=sys_r2b["c"], alpha=sys_r2b["alpha"],
            x_init=x_init_r2b, dt=dt, t_final=tf, actuation=act, disturb_fn=lambda ti: np.zeros(3), solver="pece",
        )
        met = res["metrics"]
        r2b_results[act] = met
        traj_save[f"r2b_{act}_E"] = res["E"]
        traj_save[f"r2b_{act}_X"] = res["X"]
        print(
            f"  {act:22s} | tailRMSE={met['tail_rmse_e']:.4f} | final|e|={met['final_err_norm']:.4f} | "
            f"max|e|={met['max_err_norm']:.3f} | trig={met['n_triggers']:4d} ({met['update_saving_pct']:6.2f}%) | eff={met['cum_control_effort']:5.2f}"
        )

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P5-04",
        "runtime_seconds": elapsed,
        "sympy_proofs": sym_res,
        "canonical_system": sys_can,
        "canonical_stabilization": can_results,
        "pece_vs_gl_crosscheck": gl_eq_check,
        "r2b_system": sys_r2b,
        "r2b_tipping_rescue": r2b_results,
    }
    json_path = os.path.join(ROOT, "results", "exp05_phase5_equilibrium_exploratory.json")
    npz_path = os.path.join(ROOT, "results", "exp05_phase5_equilibrium_traj.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **traj_save)
    print(f"\nCOMPLETED EXP-P5-04 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
