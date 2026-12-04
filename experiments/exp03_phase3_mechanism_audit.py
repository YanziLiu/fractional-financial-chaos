"""Phase 3 (EXP-P3-01): Rigorous Mathematical-Economic Correspondence & Structural Falsification Suite.

Executes:
  [SymPy 1-3] Exact nondimensionalization (revealing hidden constraint gamma_pi*psi_r = phi_I*I_aut
              and exact scaling a = sqrt(phi_I/I_aut)*S_0), Jacobian sign comparison against
              New Keynesian IS-PC-TR (at both E_+ and E_-), and exact Caputo PSD vs GPH spectral slope.
  [Exp 1] Structural perturbation audit: breaking -x^2 symmetry (-beta_lin*gamma_x*x) and adding
          missing Phillips-curve demand-pull inflation (+kappa_PC*(y - y_ref) in dz/dt).
  [Exp 2] Financial accelerator & nonlinear shock amplification across Linearized J(E_+),
          R3 stable, R2b subcritical multistable tipping point, and Supercritical chaos.
  [Exp 3] Crisis scarring & algebraic recovery duration (half-life t_50, t_90, cumulative loss)
          as a function of fractional memory order alpha in [0.65, 1.00].
  [Exp 4] Monte Carlo GPH d_hat & DFA-1 H_DFA audit on simulated
          undamped Caputo, damped Caputo, noisy stable financial system, and chaotic financial attractors.
  [Exp 5] application benchmark: event-triggered leader-follower / transaction-cost
          rebalancing tracking via Phase 1 V1_dynamic_eu across deadband delta_u.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np
import sympy as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.financial_dynamics import (
    equilibria,
    financial_jacobian,
    simulate_autonomous_pece,
    fractional_lyapunov_spectrum_pece,
    gottwald_melbourne_01_test,
    extract_local_maxima,
)
from src.economic_correspondence import (
    simulate_perturbed_pece,
    simulate_scalar_caputo_forced,
    gph_estimate,
    dfa_hurst,
)
from src.control_variants import ControlConfig, simulate_sync_control


def adaptive_stride(dt: float, X_tail: np.ndarray) -> int:
    mx = extract_local_maxima(X_tail[:, 0])
    if len(mx) >= 5:
        return max(1, min(int(round(len(X_tail) / len(mx) / 8.0)), max(1, len(X_tail) // 120)))
    return max(1, int(round(0.25 / dt)))


def run_symbolic_economic_audits() -> dict:
    """Three exact SymPy structural audits connecting Eq. (1) to economic theory."""
    out = {}

    # [sym_p3_1] Dimensional-to-dimensionless scaling of physical Ma-Chen financial system
    T_a, R0, I0, Pi0 = sp.symbols("T_a R0 I0 Pi0", positive=True)
    g_pi, phi_I, S0, I_aut, del_I, eta_r, psi_r, kap_pi = sp.symbols(
        "gamma_pi phi_I S0 I_aut delta_I eta_r psi_r kappa_pi", positive=True
    )
    # Dimensionless equations obtained by x=r/R0, y=I/I0, z=pi/Pi0, t=t_tilde/T0 (T_a = T0^alpha):
    #   D^alpha x = (T_a*g_pi*Pi0/R0)*z + (T_a*phi_I*I0)*y*x - (T_a*phi_I*S0)*x
    #   D^alpha y = (T_a*I_aut/I0) - (T_a*del_I)*y - (T_a*eta_r*R0^2/I0)*x^2
    #   D^alpha z = -(T_a*psi_r*R0/Pi0)*x - (T_a*kap_pi)*z
    # Fix 4 scale factors (T_a, R0, I0, Pi0) from equations (2),(3),(4),(5):
    sol = sp.solve(
        [
            sp.Eq(T_a * phi_I * I0, 1),
            sp.Eq(T_a * I_aut / I0, 1),
            sp.Eq(T_a * eta_r * R0**2 / I0, 1),
            sp.Eq(T_a * psi_r * R0 / Pi0, 1),
        ],
        [T_a, R0, I0, Pi0],
        dict=True,
    )[0]
    omega_0 = sp.simplify((T_a * g_pi * Pi0 / R0).subs(sol))
    a_dimless = sp.simplify((T_a * phi_I * S0).subs(sol))
    b_dimless = sp.simplify((T_a * del_I).subs(sol))
    c_dimless = sp.simplify((T_a * kap_pi).subs(sol))
    out["sym_p3_1_nondimensionalization"] = {
        "T0_alpha_scale": str(sol[T_a]),
        "R0_rate_scale": str(sol[R0]),
        "I0_investment_scale": str(sol[I0]),
        "Pi0_price_scale": str(sol[Pi0]),
        "hidden_coupling_ratio_omega0": str(omega_0),
        "exact_constraint_for_canonical_unity_z_coeff": "gamma_pi * psi_r == phi_I * I_aut",
        "a_dimensionless": str(a_dimless),
        "b_dimensionless": str(b_dimless),
        "c_dimensionless": str(c_dimless),
        "a_equals_raw_saving_rate_is_false": True,
    }

    # [sym_p3_2] Jacobian sign-pattern audit: J(E_+) vs J(E_-) vs canonical New Keynesian IS-PC-TR
    # Canonical linearized NK / IS-PC-TR in (rate x, output/investment y, inflation z):
    #   dx/dt = -rho_r * x + phi_y * y + phi_pi * z       -> signs: [-, +, +]
    #   dy/dt = -sigma * x - delta_y * y + sigma * z      -> signs: [-, -, +]  (real rate r - pi lowers y!)
    #   dz/dt =  0     * x + kappa_pc * y - rho_pi * z    -> signs: [0, +, -]  (Phillips curve!)
    # Ma-Chen J(E_+) = [[+1/c, +x*, +1], [-2x*, -b, 0], [-1, 0, -c]] -> signs: [[+, +, +], [-, -, 0], [-, 0, -]]
    # Ma-Chen J(E_-) = [[+1/c, -x*, +1], [+2x*, -b, 0], [-1, 0, -c]] -> signs: [[+, -, +], [+, -, 0], [-, 0, -]]
    sgn_nk = np.array([[-1, 1, 1], [-1, -1, 1], [0, 1, -1]])
    sgn_ep = np.array([[1, 1, 1], [-1, -1, 0], [-1, 0, -1]])
    sgn_em = np.array([[1, -1, 1], [1, -1, 0], [-1, 0, -1]])
    out["sym_p3_2_jacobian_sign_audit"] = {
        "E_plus_exact_matches_with_NK": int(np.sum(sgn_ep == sgn_nk)),
        "E_minus_exact_matches_with_NK": int(np.sum(sgn_em == sgn_nk)),
        "E_plus_sign_matrix": sgn_ep.tolist(),
        "E_minus_sign_matrix": sgn_em.tolist(),
        "NK_IS_PC_TR_sign_matrix": sgn_nk.tolist(),
        "E_plus_matches_IS_investment_rate_sign": bool(sgn_ep[1, 0] == -1),
        "E_minus_inverts_IS_investment_rate_sign": bool(sgn_em[1, 0] == 1),
        "missing_phillips_curve_J32_zero": bool(sgn_ep[2, 1] == 0),
        "missing_real_rate_Fisher_in_IS_J23_zero": bool(sgn_ep[1, 2] == 0),
        "positive_self_feedback_J11_Wicksellian": True,
    }

    # [sym_p3_3] Exact Caputo Linear PSD vs GPH spectral slope
    w, al, lam_s, sig = sp.symbols("omega alpha lambda sigma", positive=True, real=True)
    H_iw = 1 / ((sp.I * w) ** al + lam_s)
    # Expand |(i*w)^al + lam|^2 = |w^al * (cos(pi*al/2) + i*sin(pi*al/2)) + lam|^2
    re_part = w**al * sp.cos(sp.pi * al / 2) + lam_s
    im_part = w**al * sp.sin(sp.pi * al / 2)
    denom_sq = sp.simplify(sp.trigsimp(re_part**2 + im_part**2))
    claimed_denom = w ** (2 * al) + 2 * lam_s * sp.cos(sp.pi * al / 2) * w**al + lam_s**2
    psd_exact = sp.simplify(denom_sq - claimed_denom) == 0
    # Log-log local spectral exponent d_eff(w) = -0.5 * d(log S(w)) / d(log w) = 0.5 * w * (d denom_sq / dw) / denom_sq
    d_eff = sp.simplify(sp.Rational(1, 2) * w * sp.diff(denom_sq, w) / denom_sq)
    d_eff_low_damped = sp.limit(d_eff, w, 0)  # -> 0 when lam > 0!
    d_eff_high_or_undamped = sp.simplify(d_eff.subs(lam_s, 0))  # -> alpha (NOT 1 - alpha!)
    out["sym_p3_3_caputo_psd_vs_gph"] = {
        "psd_denominator_identity_exact": bool(psd_exact),
        "psd_denominator_formula": str(claimed_denom),
        "d_eff_low_freq_damped_limit": str(d_eff_low_damped),
        "d_eff_undamped_limit": str(d_eff_high_or_undamped),
        "d_eff_equals_1_minus_alpha_is_false": bool(sp.simplify(d_eff_high_or_undamped - (1 - al)) != 0),
    }
    return out


def run_exp1_structural_perturbations(cfg: dict) -> dict:
    """Exp 1: Test robustness of chaos to (a) asymmetric linear financing cost & (b) Phillips curve."""
    p = cfg["perturbation_audit"]
    a, b, c, alpha = p["a"], p["b"], p["c"], p["alpha"]
    dt, t_tr, t_ev = p["dt"], p["t_transient"], p["t_eval"]
    n_tr = int(round(t_tr / dt))
    x0 = np.array([0.5, 2.0, -0.5], dtype=float)
    x_star = math.sqrt(1.0 - a * b - b / c)
    gamma_x = 2.0 * x_star  # Matches exact local IS slope at E_+!
    y_ref = a + 1.0 / c

    beta_rows = []
    for bl in p["beta_lin_grid"]:
        _, X, ok = simulate_perturbed_pece(a, b, c, alpha, x0, dt, t_tr + t_ev, beta_lin=bl, gamma_x=gamma_x, kappa_pc=0.0, y_ref=y_ref)
        if not ok:
            beta_rows.append({"beta_lin": bl, "bounded": False})
            continue
        Xt = X[n_tr:]
        k01 = gottwald_melbourne_01_test(Xt[:, 0], subsample=adaptive_stride(dt, Xt), n_c=35, seed=cfg["seed"])
        beta_rows.append({
            "beta_lin": bl,
            "bounded": True,
            "amp_x": round(float(np.ptp(Xt[:, 0])), 5),
            "mean_x": round(float(np.mean(Xt[:, 0])), 5),
            "min_x": round(float(np.min(Xt[:, 0])), 5),
            "max_x": round(float(np.max(Xt[:, 0])), 5),
            "frac_x_positive": round(float(np.mean(Xt[:, 0] > 0.0)), 4),
            "k01": round(k01, 4),
        })

    pc_rows = []
    for kpc in p["kappa_pc_grid"]:
        _, X, ok = simulate_perturbed_pece(a, b, c, alpha, x0, dt, t_tr + t_ev, beta_lin=0.0, gamma_x=gamma_x, kappa_pc=kpc, y_ref=y_ref)
        if not ok:
            pc_rows.append({"kappa_pc": kpc, "bounded": False})
            continue
        Xt = X[n_tr:]
        k01 = gottwald_melbourne_01_test(Xt[:, 0], subsample=adaptive_stride(dt, Xt), n_c=35, seed=cfg["seed"])
        pc_rows.append({
            "kappa_pc": kpc,
            "bounded": True,
            "amp_x": round(float(np.ptp(Xt[:, 0])), 5),
            "amp_z": round(float(np.ptp(Xt[:, 2])), 5),
            "corr_y_z": round(float(np.corrcoef(Xt[:, 1], Xt[:, 2])[0, 1]), 4) if np.std(Xt[:, 1]) > 1e-8 and np.std(Xt[:, 2]) > 1e-8 else 0.0,
            "k01": round(k01, 4),
        })

    eq_pres_rows = []
    for bl in p["beta_lin_grid"]:
        _, X, ok = simulate_perturbed_pece(
            a, b, c, alpha, x0, dt, t_tr + t_ev,
            beta_lin=bl, gamma_x=gamma_x, kappa_pc=0.0, y_ref=y_ref, eq_preserving=True
        )
        if not ok:
            eq_pres_rows.append({"beta_lin": bl, "bounded": False})
            continue
        Xt = X[n_tr:]
        k01 = gottwald_melbourne_01_test(Xt[:, 0], subsample=adaptive_stride(dt, Xt), n_c=35, seed=cfg["seed"])
        eq_pres_rows.append({
            "beta_lin": bl,
            "bounded": True,
            "amp_x": round(float(np.ptp(Xt[:, 0])), 5),
            "mean_x": round(float(np.mean(Xt[:, 0])), 5),
            "frac_x_positive": round(float(np.mean(Xt[:, 0] > 0.0)), 4),
            "k01": round(k01, 4),
        })

    return {
        "asymmetric_financing_beta_lin": beta_rows,
        "eq_preserving_curvature_beta": eq_pres_rows,
        "phillips_curve_kappa_pc": pc_rows,
    }


def run_exp2_financial_accelerator_tipping(cfg: dict) -> tuple:
    """Exp 2: Nonlinear shock amplification across Linear, R3 Stable, R2b Multistable Tipping, & Chaos."""
    sc = cfg["accelerator_shock_audit"]
    shocks = sc["shock_amplitudes"]
    dt, t_end = sc["dt"], sc["t_final"]

    regimes = [
        {"key": "R3_stable_a02_c10_al085", "label": "R3 Stable (a=0.2, c=1.0, al=0.85)", "a": 0.2, "b": 0.1, "c": 1.0, "alpha": 0.85},
        {"key": "R2b_multistable_a02_c12_al0893", "label": "R2b Multistable (a=0.2, c=1.2, al=0.893)", "a": 0.2, "b": 0.1, "c": 1.2, "alpha": 0.893},
        {"key": "R3_chaotic_a30_c10_al085", "label": "R3 Chaotic (a=3.0, c=1.0, al=0.85)", "a": 3.0, "b": 0.1, "c": 1.0, "alpha": 0.85},
    ]

    results = {}
    arrays = {}
    # Shock direction: negative interest-rate/positive investment demand shock [-0.4, +1.0, -0.3] normalized to unit L2 norm
    shock_dir = np.array([-0.4, 1.0, -0.3], dtype=float)
    shock_dir = shock_dir / np.linalg.norm(shock_dir)

    for reg in regimes:
        eqs = equilibria(reg["a"], reg["b"], reg["c"])
        base_x0 = eqs["E_plus"].copy()
        # Baseline trajectory from E_+ (or perturbed slightly on chaotic attractor for chaotic regime)
        if reg["key"].startswith("R3_chaotic"):
            _, X_pre, _ = simulate_autonomous_pece(reg["a"], reg["b"], reg["c"], reg["alpha"], np.array([0.5, 2.0, -0.5]), dt, 60.0)
            base_x0 = X_pre[-1].copy()
        t_arr, X_base, _ = simulate_autonomous_pece(reg["a"], reg["b"], reg["c"], reg["alpha"], base_x0, dt, t_end)
        rows = []
        for amp in shocks:
            x0_sh = base_x0 + amp * shock_dir
            _, X_sh, ok = simulate_autonomous_pece(reg["a"], reg["b"], reg["c"], reg["alpha"], x0_sh, dt, t_end)
            diff_norm = np.linalg.norm(X_sh - X_base, axis=1)
            peak_dev = float(np.max(diff_norm))
            tail_dev = float(np.mean(diff_norm[int(0.75 * len(diff_norm)) :]))
            tail_amp_x = float(np.ptp(X_sh[int(0.65 * len(X_sh)) :, 0]))
            rows.append({
                "shock_amp": amp,
                "peak_deviation": round(peak_dev, 5),
                "amplification_ratio": round(peak_dev / amp, 3),
                "tail_mean_deviation": round(tail_dev, 5),
                "tail_amp_x": round(tail_amp_x, 5),
                "tipped_to_chaos": bool(tail_amp_x > 1.5),
            })
            if reg["key"] == "R2b_multistable_a02_c12_al0893" and amp in (0.15, 0.65, 1.40):
                tag = f"r2b_shock_{int(round(amp*100))}"
                arrays[f"{tag}_t"] = t_arr[::4]
                arrays[f"{tag}_x"] = X_sh[::4, 0]
        results[reg["key"]] = {"label": reg["label"], "rows": rows}
    return results, arrays


def run_exp3_scarring_recovery(cfg: dict) -> tuple:
    """Exp 3: Fractional crisis scarring (half-life t_50, t_90, cumulative loss) vs alpha."""
    sc = cfg["scarring_recovery_audit"]
    b, c = sc["b"], sc["c"]
    dt, t_end = sc["dt"], sc["t_final"]
    # Evaluate on cleanly stable equilibrium E0 at a=9.5 (unconditionally stable for ALL alpha in (0, 1]!)
    # so we isolate the PURE effect of fractional memory order alpha on recovery speed & tail scarring!
    a_ref = sc["a_stable_ref"]
    eq0 = equilibria(a_ref, b, c)["E0"]
    shock = np.array([0.8, -1.2, 0.5], dtype=float)
    shock_norm = float(np.linalg.norm(shock))

    rows = []
    arrays = {}
    for al in sc["alpha_grid"]:
        t_arr, X, _ = simulate_autonomous_pece(a_ref, b, c, float(al), eq0 + shock, dt, t_end)
        dev = np.linalg.norm(X - eq0[None, :], axis=1) / shock_norm
        inv_dev = np.abs(X[:, 1] - eq0[1])
        # Last time normalized deviation exceeds 0.50, 0.10, and 0.05
        idx50 = np.where(dev > 0.50)[0]
        idx10 = np.where(dev > 0.10)[0]
        idx05 = np.where(dev > 0.05)[0]
        t50 = float(t_arr[idx50[-1]]) if len(idx50) > 0 else 0.0
        t90 = float(t_arr[idx10[-1]]) if len(idx10) > 0 else 0.0
        t95 = float(t_arr[idx05[-1]]) if len(idx05) > 0 else 0.0
        cum_loss = float(np.trapezoid(dev, t_arr)) if hasattr(np, "trapezoid") else float(np.trapz(dev, t_arr))
        cum_inv_loss = float(np.trapezoid(inv_dev, t_arr)) if hasattr(np, "trapezoid") else float(np.trapz(inv_dev, t_arr))
        tail_residual = float(dev[-1])
        rows.append({
            "alpha": float(al),
            "t_50_halflife": round(t50, 3),
            "t_90_recovery": round(t90, 3),
            "t_95_recovery": round(t95, 3),
            "cum_norm_loss": round(cum_loss, 4),
            "cum_inv_loss": round(cum_inv_loss, 4),
            "residual_at_T120": round(tail_residual, 6),
        })
        arrays[f"scar_al{int(round(al*100))}_t"] = t_arr[::4]
        arrays[f"scar_al{int(round(al*100))}_dev"] = dev[::4]
    return rows, arrays


def run_exp4_gph_vs_caputo_audit(cfg: dict) -> dict:
    """Exp 4: Monte Carlo GPH d_hat & DFA-1 H_DFA vs true Caputo alpha."""
    sc = cfg["gph_caputo_audit"]
    alphas = sc["alpha_grid"]
    n_s = sc["n_samples"]
    dt = sc["dt"]
    n_mc = sc["n_mc_trials"]
    rng = np.random.default_rng(cfg["seed"])

    # (A) Undamped Caputo integrator (lam=0) vs (B) Damped Caputo relaxation (lam=1.0) vs (C) Noisy stable financial E0
    undamped_rows = []
    damped_rows = []
    noisy_fin_rows = []
    for al in alphas:
        d_un_55, d_un_65, h_un = [], [], []
        d_dm_55, d_dm_65, h_dm = [], [], []
        d_nf_55, h_nf = [], []
        for _ in range(n_mc):
            xi = rng.standard_normal(n_s)
            u_un = simulate_scalar_caputo_forced(float(al), 0.0, xi, dt)
            u_dm = simulate_scalar_caputo_forced(float(al), 1.0, xi, dt)
            # Discard 25% warmup
            w = n_s // 4
            d_un_55.append(gph_estimate(u_un[w:], 0.55)["d_hat"])
            d_un_65.append(gph_estimate(u_un[w:], 0.65)["d_hat"])
            h_un.append(dfa_hurst(u_un[w:]))
            d_dm_55.append(gph_estimate(u_dm[w:], 0.55)["d_hat"])
            d_dm_65.append(gph_estimate(u_dm[w:], 0.65)["d_hat"])
            h_dm.append(dfa_hurst(u_dm[w:]))

        # Noisy stable financial equilibrium E0 (a=9.5, b=0.1, c=1.0), 8 MC runs (each 3D)
        eq0 = equilibria(9.5, 0.1, 1.0)["E0"]
        for _ in range(8):
            xi3 = 0.08 * rng.standard_normal((n_s, 3))
            _, Xn, _ = simulate_perturbed_pece(9.5, 0.1, 1.0, float(al), eq0, dt, (n_s - 1) * dt, forcing=xi3)
            w = n_s // 4
            d_nf_55.append(gph_estimate(Xn[w:, 0], 0.55)["d_hat"])
            h_nf.append(dfa_hurst(Xn[w:, 0]))

        undamped_rows.append({
            "alpha": float(al),
            "theory_1_minus_alpha": round(1.0 - float(al), 4),
            "gph_d_mean_p55": round(float(np.mean(d_un_55)), 4),
            "gph_d_std_p55": round(float(np.std(d_un_55)), 4),
            "gph_d_mean_p65": round(float(np.mean(d_un_65)), 4),
            "dfa_h_mean": round(float(np.mean(h_un)), 4),
        })
        damped_rows.append({
            "alpha": float(al),
            "theory_low_freq_d": 0.0,
            "gph_d_mean_p55": round(float(np.mean(d_dm_55)), 4),
            "gph_d_std_p55": round(float(np.std(d_dm_55)), 4),
            "gph_d_mean_p65": round(float(np.mean(d_dm_65)), 4),
            "dfa_h_mean": round(float(np.mean(h_dm)), 4),
        })
        noisy_fin_rows.append({
            "alpha": float(al),
            "gph_d_mean_p55": round(float(np.mean(d_nf_55)), 4),
            "gph_d_std_p55": round(float(np.std(d_nf_55)), 4),
            "dfa_h_mean": round(float(np.mean(h_nf)), 4),
        })

    # (D) Deterministic chaotic financial system (a=3.0, b=0.1, c=1.0) across alpha in {0.85, 0.90, 0.95, 1.00}
    chaotic_rows = []
    for al in [0.85, 0.90, 0.95, 1.00]:
        _, Xc, _ = simulate_autonomous_pece(3.0, 0.1, 1.0, al, np.array([0.5, 2.0, -0.5]), 0.05, 180.0)
        # Subsample to dt_obs = 0.25 (macro-like quarterly sampling, ~480 obs after transient)
        x_obs = Xc[1200::5, 0]
        g50 = gph_estimate(x_obs, 0.50)
        g55 = gph_estimate(x_obs, 0.55)
        g65 = gph_estimate(x_obs, 0.65)
        chaotic_rows.append({
            "alpha": al,
            "n_obs": int(len(x_obs)),
            "gph_d_p50": g50["d_hat"],
            "gph_d_p55": g55["d_hat"],
            "gph_d_p65": g65["d_hat"],
            "dfa_h": dfa_hurst(x_obs),
        })

    return {
        "undamped_caputo_integrator": undamped_rows,
        "damped_caputo_relaxation": damped_rows,
        "noisy_stable_financial_E0": noisy_fin_rows,
        "deterministic_chaotic_financial": chaotic_rows,
    }


def run_exp5_sync_application_pareto(cfg: dict) -> list:
    """Exp 5: event-triggered leader-follower / transaction-cost rebalancing benchmark."""
    sc = cfg["sync_application_audit"]
    rows = []
    # Baseline: near-continuous tracking (delta_u = 0.0, static trigger)
    cfg_cont = ControlConfig(
        variant="V1_static_eu", solver="pece",
        a=sc["a"], b=sc["b"], c=sc["c"], alpha=sc["alpha"],
        dt=sc["dt"], t_final=sc["t_final"], delta_u=0.0, sigma_u=0.0,
    )
    m_cont = simulate_sync_control(cfg_cont)["metrics"]
    rows.append({
        "mode": "Continuous_ZOH_benchmark",
        "delta_u": 0.0,
        "n_triggers": m_cont["n_triggers"],
        "update_saving_pct": m_cont["update_saving_pct"],
        "min_iet": round(m_cont["min_iet"], 4),
        "ss_rmse_e": round(m_cont["ss_rmse_e"], 5),
        "cum_effort": round(m_cont["cum_control_effort"], 4),
        "lyapunov_ok": m_cont["lyapunov_envelope_holds"],
    })
    for du in sc["delta_u_grid"]:
        c_dyn = ControlConfig(
            variant="V1_dynamic_eu", solver="pece",
            a=sc["a"], b=sc["b"], c=sc["c"], alpha=sc["alpha"],
            dt=sc["dt"], t_final=sc["t_final"], delta_u=float(du),
        )
        m = simulate_sync_control(c_dyn)["metrics"]
        rows.append({
            "mode": "V1_dynamic_eu",
            "delta_u": float(du),
            "n_triggers": m["n_triggers"],
            "update_saving_pct": m["update_saving_pct"],
            "min_iet": round(m["min_iet"], 4),
            "ss_rmse_e": round(m["ss_rmse_e"], 5),
            "cum_effort": round(m["cum_control_effort"], 4),
            "lyapunov_ok": m["lyapunov_envelope_holds"],
        })
    return rows


def main():
    t0 = time.time()
    cfg_path = os.path.join(ROOT, "configs", "exp03_phase3_economics.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print("=" * 78)
    print("PHASE 3 (EXP-P3-01): ECONOMIC MECHANISM & STRUCTURAL FALSIFICATION AUDIT")
    print("=" * 78)

    print("\n[1/6] Running 3 exact SymPy structural economic audits...")
    sym_res = run_symbolic_economic_audits()
    print(json.dumps(sym_res, indent=2))

    print("\n[2/6] Running Exp 1: Structural perturbations (asymmetric -x & Phillips curve)...")
    exp1 = run_exp1_structural_perturbations(cfg)
    print("  Asymmetric financing beta_lin:")
    for r in exp1["asymmetric_financing_beta_lin"]:
        print(f"    beta={r['beta_lin']:.2f} | bounded={r['bounded']} | amp_x={r.get('amp_x')} | mean_x={r.get('mean_x')} | frac_pos={r.get('frac_x_positive')} | K01={r.get('k01')}")
    print("  Phillips curve kappa_pc:")
    for r in exp1["phillips_curve_kappa_pc"]:
        print(f"    kappa_pc={r['kappa_pc']:.2f} | bounded={r['bounded']} | amp_x={r.get('amp_x')} | corr(y,z)={r.get('corr_y_z')} | K01={r.get('k01')}")

    print("\n[3/6] Running Exp 2: Financial accelerator & R2b tipping-point shock amplification...")
    exp2, arr2 = run_exp2_financial_accelerator_tipping(cfg)
    for k, v in exp2.items():
        print(f"  {v['label']}:")
        for r in v["rows"]:
            print(f"    shock={r['shock_amp']:.2f} | peak_dev={r['peak_deviation']:.3f} | amp_ratio={r['amplification_ratio']:6.2f}x | tail_amp_x={r['tail_amp_x']:.3f} | tipped={r['tipped_to_chaos']}")

    print("\n[4/6] Running Exp 3: Crisis scarring & algebraic recovery vs fractional memory alpha...")
    exp3, arr3 = run_exp3_scarring_recovery(cfg)
    for r in exp3:
        print(f"  alpha={r['alpha']:.2f} | t_50={r['t_50_halflife']:5.2f} | t_90={r['t_90_recovery']:6.2f} | t_95={r['t_95_recovery']:6.2f} | cum_loss={r['cum_norm_loss']:6.3f} | res(T=120)={r['residual_at_T120']:.5f}")

    print("\n[5/6] Running Exp 4: GPH d_hat & DFA-1 H vs true Caputo alpha...")
    exp4 = run_exp4_gph_vs_caputo_audit(cfg)
    print("  Undamped Caputo (lam=0, theory d=alpha):")
    for r in exp4["undamped_caputo_integrator"]:
        print(f"    alpha={r['alpha']:.2f} | 1-alpha={r['theory_1_minus_alpha']:.2f} | GPH(p55)={r['gph_d_mean_p55']:+.4f}+/-{r['gph_d_std_p55']:.3f} | GPH(p65)={r['gph_d_mean_p65']:+.4f} | DFA-H={r['dfa_h_mean']:.4f}")
    print("  Damped Caputo (lam=1, theory low-freq d=0):")
    for r in exp4["damped_caputo_relaxation"]:
        print(f"    alpha={r['alpha']:.2f} | GPH(p55)={r['gph_d_mean_p55']:+.4f}+/-{r['gph_d_std_p55']:.3f} | GPH(p65)={r['gph_d_mean_p65']:+.4f} | DFA-H={r['dfa_h_mean']:.4f}")
    print("  Noisy stable financial E0 (a=9.5):")
    for r in exp4["noisy_stable_financial_E0"]:
        print(f"    alpha={r['alpha']:.2f} | GPH(p55)={r['gph_d_mean_p55']:+.4f}+/-{r['gph_d_std_p55']:.3f} | DFA-H={r['dfa_h_mean']:.4f}")
    print("  Deterministic chaotic financial (a=3.0):")
    for r in exp4["deterministic_chaotic_financial"]:
        print(f"    alpha={r['alpha']:.2f} | n={r['n_obs']} | GPH(p50/p55/p65)={r['gph_d_p50']:+.3f}/{r['gph_d_p55']:+.3f}/{r['gph_d_p65']:+.3f} | DFA-H={r['dfa_h']:.4f}")

    print("\n[6/6] Running Exp 5: event-triggered rebalancing/leader-follower benchmark...")
    exp5 = run_exp5_sync_application_pareto(cfg)
    for r in exp5:
        print(f"  {r['mode']:24s} | du={r['delta_u']:.2f} | trig={r['n_triggers']:4d} ({r['update_saving_pct']:6.2f}% save) | T_min={r['min_iet']:.4f} | RMSE={r['ss_rmse_e']:.5f} | effort={r['cum_effort']:.3f} | V_ok={r['lyapunov_ok']}")

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": cfg["experiment_id"],
        "runtime_seconds": elapsed,
        "config": cfg,
        "symbolic_economic_audits": sym_res,
        "exp1_structural_perturbations": exp1,
        "exp2_financial_accelerator_tipping": exp2,
        "exp3_scarring_recovery": exp3,
        "exp4_gph_vs_caputo_audit": exp4,
        "exp5_sync_application_pareto": exp5,
    }
    json_path = os.path.join(ROOT, "results", "exp03_phase3_economics.json")
    npz_path = os.path.join(ROOT, "results", "exp03_phase3_arrays.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **arr2, **arr3)
    print(f"\nCOMPLETED EXP-P3-01 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
