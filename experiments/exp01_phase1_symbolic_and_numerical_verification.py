#!/usr/bin/env python3
"""EXP-P1-01: Phase 1 Symbolic Verification, Counterexamples, Solver Benchmarks,
and Independent Cross-Verification of Revised Event-Triggered Control Theory.

Every assertion is verified symbolically (SymPy) and cross-checked numerically
using two independent full-history fractional ODE solvers (PECE and GL).
All outputs are saved cleanly to results/ and logged to logs/.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import sympy as sp

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.control_variants import (
    ControlConfig,
    compute_dual_uub_bounds,
    compute_ideal_control,
    compute_volterra_t_min_bound,
    default_disturbance,
    default_uncertainty,
    financial_nominal_rhs,
    simulate_sync_control,
)
from src.fractional_solvers import benchmark_solvers

CONFIG_PATH = os.path.join(ROOT_DIR, "configs", "exp01_phase1_theory.json")
RES_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)


def run_symbolic_verifications() -> dict:
    """Machine-check all key algebraic identities and counterexamples via SymPy."""
    out = {}

    # 1. RL vs Caputo initial-value term on test function e(t) = e0 + c1 * t^nu (nu > 1)
    t, tau, e0, c1 = sp.symbols("t tau e0 c1", positive=True)
    alpha, nu = sp.symbols("alpha nu", positive=True)
    # _0 I_t^{1-alpha} (e0 + c1*t^nu) = e0 * t^{1-alpha}/Gamma(2-alpha) + c1*Gamma(nu+1)/Gamma(nu+2-alpha) * t^{nu+1-alpha}
    I_orig = e0 * t ** (1 - alpha) / sp.gamma(2 - alpha) + c1 * sp.gamma(nu + 1) / sp.gamma(nu + 2 - alpha) * t ** (
        nu + 1 - alpha
    )
    dI_orig = sp.simplify(sp.diff(I_orig, t))
    caputo_exact = c1 * sp.gamma(nu + 1) / sp.gamma(nu + 1 - alpha) * t ** (nu - alpha)
    diff_orig = sp.simplify(sp.gammasimp(dI_orig - caputo_exact))
    expected_sing = e0 * t ** (-alpha) / sp.gamma(1 - alpha)
    check_orig_gap = sp.simplify(sp.gammasimp(diff_orig - expected_sing)) == 0

    # Caputo-compatible shifted integral _0 I_t^{1-alpha}(e(t) - e0)
    I_shift = c1 * sp.gamma(nu + 1) / sp.gamma(nu + 2 - alpha) * t ** (nu + 1 - alpha)
    dI_shift = sp.simplify(sp.diff(I_shift, t))
    check_shift_exact = sp.simplify(sp.gammasimp(dI_shift - caputo_exact)) == 0

    out["sym_1_rl_vs_caputo"] = {
        "original_gap_equals_e0_t_minus_alpha_over_Gamma_1_minus_alpha": bool(check_orig_gap),
        "shifted_sliding_surface_derivative_exact_match": bool(check_shift_exact),
        "gap_formula": str(expected_sing),
    }

    # 2. Exact nonlinear feedforward mismatch Delta F_e = F_e(e,x,y) - F_e(et,xt,yt)
    a, b, c = sp.symbols("a b c", real=True)
    x1, x2, x3, y1, y2, y3, e1, e2, e3 = sp.symbols("x1 x2 x3 y1 y2 y3 e1 e2 e3", real=True)
    ex1, ex2, ex3 = sp.symbols("ex1 ex2 ex3", real=True)  # x(t_k) - x(t)
    ey1, ey2, ey3 = sp.symbols("ey1 ey2 ey3", real=True)  # y(t_k) - y(t)
    ee1, ee2, ee3 = sp.symbols("ee1 ee2 ee3", real=True)  # e(t_k) - e(t)
    # Sampled values: xt = x + ex, yt = y + ey, et = e + ee
    xt1, xt2, xt3 = x1 + ex1, x2 + ex2, x3 + ex3
    yt1, yt2, yt3 = y1 + ey1, y2 + ey2, y3 + ey3
    et1, et2, et3 = e1 + ee1, e2 + ee2, e3 + ee3

    def Fe(ev, xv, yv):
        return sp.Matrix(
            [
                ev[2] + (yv[1] - a) * ev[0] + xv[0] * ev[1],
                -b * ev[1] - (yv[0] + xv[0]) * ev[0],
                -ev[0] - c * ev[2],
            ]
        )

    dFe_exact = sp.expand(Fe((e1, e2, e3), (x1, x2, x3), (y1, y2, y3)) - Fe((et1, et2, et3), (xt1, xt2, xt3), (yt1, yt2, yt3)))
    dFe_orig_claimed = sp.expand(Fe((e1, e2, e3), (x1, x2, x3), (y1, y2, y3)) - Fe((et1, et2, et3), (x1, x2, x3), (y1, y2, y3)))
    missing_terms = sp.simplify(dFe_exact - dFe_orig_claimed)
    out["sym_2_feedforward_mismatch"] = {
        "missing_terms_in_unmodified_trigger": [str(m) for m in missing_terms],
        "nonzero_missing_components": [i + 1 for i, m in enumerate(missing_terms) if m != 0],
    }

    # 3. Exact saturation bound + adaptive cross-term cancellation (completing the square)
    z, delta, rho, rho_hat, gam, mu = sp.symbols("z delta rho rho_hat gam mu", positive=True)
    # Inside boundary layer |z| <= delta: g(z) = z - z^2/delta
    g_sat = z - z ** 2 / delta
    z_opt = sp.solve(sp.diff(g_sat, z), z)[0]
    max_g_sat = sp.simplify(g_sat.subs(z, z_opt))
    # Exact algebraic identity for sigma-modified adaptive channel + boundary-layer residual
    lhs_ad = -(mu / gam) * (rho_hat - rho) * rho_hat + (delta / 4) * rho_hat
    rhs_ad = -(mu / (2 * gam)) * (rho_hat - rho) ** 2 + (mu / (2 * gam)) * rho ** 2 + (gam * delta ** 2) / (32 * mu)
    diff_ad = sp.factor(sp.simplify(lhs_ad - rhs_ad))
    # Exact non-positive perfect square: -(mu/(2*gam))*(rho_hat - gam*delta/(4*mu))^2 <= 0 identically!
    expected_sq = -(mu / (2 * gam)) * (rho_hat - gam * delta / (4 * mu)) ** 2
    check_sq = sp.simplify(diff_ad - expected_sq) == 0

    # Optimal leakage mu_opt minimizing (mu/(2*gam))*rho^2 + (gam*delta^2)/(32*mu)
    c_leak = (mu / (2 * gam)) * rho ** 2 + (gam * delta ** 2) / (32 * mu)
    mu_opt = sp.solve(sp.diff(c_leak, mu), mu)[0]
    min_c_leak = sp.simplify(c_leak.subs(mu, mu_opt))

    out["sym_3_saturation_and_adaptive"] = {
        "max_boundary_layer_residual": str(max_g_sat),
        "exact_perfect_square_identity_holds": bool(check_sq),
        "perfect_square_difference": str(expected_sq),
        "optimal_mu_over_gamma": str(sp.simplify(mu_opt / gam)),
        "min_adaptive_constant": str(min_c_leak),
    }

    # 4. Algebraic counterexample to the passive-auxiliary Young-inequality bound when eta > 0
    eta_v, beta_v, sig_v, e_tk_v, eps_v, d0_v = sp.symbols("eta beta sigma e_tk eps d0", positive=True)
    # Exact eta*dot{eta} = -beta*eta^2 + eta*(sigma*e_tk - eps)
    # Claimed upper bound = -(beta - 1/2)*eta^2 + d0^2/2
    # Evaluate at eps = 0 (immediately after trigger)
    violation = sp.simplify((-beta_v * eta_v ** 2 + eta_v * sig_v * e_tk_v) - (-(beta_v - sp.Rational(1, 2)) * eta_v ** 2 + d0_v ** 2 / 2))
    # Concrete counterexample values: beta=1.2, sigma=0.18, d0=0.025, e_tk=2.0, eta=0.3
    viol_num = float(violation.subs({beta_v: 1.2, sig_v: 0.18, d0_v: 0.025, e_tk_v: 2.0, eta_v: 0.3}))
    out["sym_4_young_eqS10_counterexample"] = {
        "violation_formula_at_eps_0": str(violation),
        "concrete_example_params": {"beta": 1.2, "sigma": 0.18, "d0": 0.025, "e_tk": 2.0, "eta": 0.3, "eps": 0.0},
        "lhs_minus_claimed_rhs": round(viol_num, 6),
        "claimed_inequality_violated": bool(viol_num > 0),
    }

    # 5. Exact Volterra alpha-Holder integral identity
    tk_s, t_s = sp.symbols("t_k t", positive=True)
    # Assume t > t_k > 0 via t_s = tk_s + Dt
    Dt = sp.symbols("Delta_t", positive=True)
    t_sub = tk_s + Dt
    I1 = sp.integrate((tk_s - tau) ** (alpha - 1) - (t_sub - tau) ** (alpha - 1), (tau, 0, tk_s))
    I2 = sp.integrate((t_sub - tau) ** (alpha - 1), (tau, tk_s, t_sub))
    total_I = sp.simplify(I1 + I2)
    expected_I = (2 * Dt ** alpha + tk_s ** alpha - (tk_s + Dt) ** alpha) / alpha
    check_volterra = sp.simplify(total_I - expected_I) == 0
    out["sym_5_volterra_holder_identity"] = {
        "exact_integral_identity_holds": bool(check_volterra),
        "exact_expression": str(expected_I),
        "uniform_upper_bound_times_Gamma_alpha": f"2 * Delta_t**alpha / Gamma(alpha + 1)",
    }

    # 6. Exact Mittag-Leffler split-integral UUB error bound constant C(alpha)
    Delta_opt, s_bar, M_sdot = sp.symbols("Delta s_bar M_sdot", positive=True)
    # Parameterize alpha = 1/(1 + r) with r > 0 so BOTH alpha > 0 and 1 - alpha > 0 hold strictly in SymPy!
    r_pos = sp.Symbol("r_pos", positive=True)
    al_sub = 1 / (1 + r_pos)
    f_split = M_sdot / (al_sub * sp.gamma(al_sub)) * Delta_opt ** al_sub + 2 * s_bar / sp.gamma(al_sub) * Delta_opt ** (al_sub - 1)
    d_star = sp.solve(sp.diff(f_split, Delta_opt), Delta_opt)[0]
    f_min = f_split.subs(Delta_opt, d_star)
    expected_fmin = (2 ** al_sub / (sp.gamma(al_sub + 1) * (1 - al_sub) ** (1 - al_sub))) * (s_bar ** al_sub) * (M_sdot ** (1 - al_sub))
    ratio_simp = sp.simplify(sp.powsimp(sp.factor(sp.gammasimp(f_min / expected_fmin)), combine="exp", force=True))
    check_fmin = ratio_simp == 1
    out["sym_6_mittag_leffler_uub_bound"] = {
        "optimal_split_Delta": "2*(1 - alpha)*s_bar / M_sdot",
        "exact_closed_form_verified": bool(check_fmin),
        "closed_form_C_alpha": "2**alpha / (Gamma(alpha + 1) * (1 - alpha)**(1 - alpha))",
        "C_alpha_values": {
            str(av): round(float((2 ** av) / (math.gamma(av + 1.0) * ((1.0 - av) ** (1.0 - av)))), 4)
            for av in [0.70, 0.80, 0.85, 0.90, 0.95]
        },
    }

    # 7. Exact symbolic verification of V0 unmodified-trigger blow-up & non-asymptoticity
    # Check: if e(t) == e0 != 0 and u(0) cancels F_e(e0, E0, E0+e0) + d0, then ||e(0)-e(t)|| == 0 < sigma||e0||+delta_0
    # so trigger never fires, while s(t) = Lambda*e0*t -> infinity and rho_hat(t) ~ (gamma*lambda*|e0|/mu)*t -> infinity.
    lam_s = sp.symbols("lam", positive=True)
    s_linear = lam_s * e0 * t
    # Exact ODE solution for dot{rho} + mu*rho = gamma*lam*e0*t, rho(0) = rho0
    rho_fn = sp.Function("rho")
    ode_sol = sp.dsolve(sp.Eq(rho_fn(t).diff(t) + mu * rho_fn(t), gam * s_linear), rho_fn(t), ics={rho_fn(0): rho})
    out["sym_7_v0_blowup_closed_form"] = {
        "s_t_under_constant_error_e0": str(s_linear),
        "rho_hat_t_closed_form": str(sp.simplify(ode_sol.rhs)),
        "asymptotic_growth_rate_of_rho_hat": str(gam * lam_s * e0 / mu),
    }

    # 8. Exact zero-slack signed saturation inequality (Lemma 1(iii)):
    #    For all s >= 0, rho >= 0, kap > 0, delta > 0:
    #      rho*s - kap*s*sat(s/delta) <= (rho - kap)*s + kap*delta/4,
    #    and when rho <= kap, inside |s| <= delta: rho*s - (kap/delta)*s^2 <= rho^2*delta/(4*kap).
    kap_s = sp.symbols("kap", positive=True)
    # Inside |s| <= delta (represented by z > 0):
    diff_signed_in = sp.factor((rho * z - kap_s * z ** 2 / delta) - ((rho - kap_s) * z + kap_s * delta / 4))
    expected_signed_in = -kap_s * (2 * z - delta) ** 2 / (4 * delta)
    check_signed_in = sp.simplify(diff_signed_in - expected_signed_in) == 0
    # General non-negative envelope when rho >= 0: max over z in [0, delta] of m*z - (kap/delta)*z^2 is m^2*delta/(4*kap)
    m_s = sp.symbols("m_cap", positive=True)
    diff_m_in = sp.factor((m_s * z - kap_s * z ** 2 / delta) - (m_s ** 2 * delta / (4 * kap_s)))
    expected_m_in = -(2 * kap_s * z - delta * m_s) ** 2 / (4 * delta * kap_s)
    check_m_in = sp.simplify(diff_m_in - expected_m_in) == 0

    out["sym_8_signed_saturation_exact"] = {
        "signed_inside_bl_exact_perfect_square": bool(check_signed_in),
        "signed_inside_bl_diff": str(expected_signed_in),
        "general_capped_inside_bl_exact_perfect_square": bool(check_m_in),
        "general_capped_inside_bl_diff": str(expected_m_in),
    }

    # 9. Exact weighted decoupled (s, eta) Young-cancellation identity (Theorem 1 Stage 2):
    #    With W = 0.5 ||s||^2 + w_e * eta (w_e > 0) and dot{eta} = -beta*eta + (1/(2*sig_u))*(sig_u^2 ||s||^2 + del_u^2 - ||e_u||^2),
    #    applying s^T e_u <= (sig_u/(2*w_e))||s||^2 + (w_e/(2*sig_u))||e_u||^2 cancels ||e_u||^2 IDENTICALLY for every w_e > 0!
    s_n, eu_n, w_e, sig_u_s, del_u_s, beta_s, eta_n = sp.symbols("s_n eu_n w_e sig_u del_u beta eta_n", positive=True)
    young_rhs = (sig_u_s / (2 * w_e)) * s_n ** 2 + (w_e / (2 * sig_u_s)) * eu_n ** 2
    w_eta_dot = w_e * (-beta_s * eta_n + (1 / (2 * sig_u_s)) * (sig_u_s ** 2 * s_n ** 2 + del_u_s ** 2 - eu_n ** 2))
    combined = sp.simplify(young_rhs + w_eta_dot)
    expected_comb = -w_e * beta_s * eta_n + (sig_u_s / 2) * (w_e + 1 / w_e) * s_n ** 2 + w_e * del_u_s ** 2 / (2 * sig_u_s)
    check_w_cancel = sp.simplify(combined - expected_comb) == 0
    # Verify eu_n completely eliminated:
    no_eu = eu_n not in combined.free_symbols

    out["sym_9_weighted_decoupled_iss_identity"] = {
        "eu_squared_cancels_identically_for_all_w_eta": bool(check_w_cancel and no_eu),
        "effective_s_squared_coeff": str(sp.simplify((sig_u_s / 2) * (w_e + 1 / w_e))),
        "trigger_deadband_const": str(w_e * del_u_s ** 2 / (2 * sig_u_s)),
    }

    # 10. Nominal drive-system global boundedness via V_x = 0.5*(x1^2 + x2^2 + x3^2)
    a_p, b_p, c_p = sp.symbols("a_p b_p c_p", positive=True)
    vx_inner = sp.expand(x1 * (x3 + (x2 - a_p) * x1) + x2 * (1 - b_p * x2 - x1 ** 2) + x3 * (-x1 - c_p * x3))
    vx_target = -a_p * x1 ** 2 - (b_p / 2) * x2 ** 2 - c_p * x3 ** 2 + 1 / (2 * b_p)
    vx_slack = sp.factor(sp.simplify(vx_inner - vx_target))
    expected_vx_slack = -(b_p * x2 - 1) ** 2 / (2 * b_p)
    out["sym_10_nominal_drive_boundedness"] = {
        "exact_nonlinear_cancellation_holds": bool(sp.simplify(vx_inner - (-a_p * x1 ** 2 - b_p * x2 ** 2 - c_p * x3 ** 2 + x2)) == 0),
        "young_perfect_square_slack_exact": bool(sp.simplify(vx_slack - expected_vx_slack) == 0),
        "slack_formula": str(vx_slack),
    }

    # 11. History-aware post-transient Volterra split integral on [0, T_tr] U [T_tr, t_k] U [t_k, t]
    t_s, tk_s, Ttr_s, Mg_s, Me_s = sp.symbols("t_s tk_s Ttr_s Mg_s Me_s", positive=True)
    I_early = (tk_s ** alpha - (tk_s - Ttr_s) ** alpha - t_s ** alpha + (t_s - Ttr_s) ** alpha) / alpha
    I_mid = ((tk_s - Ttr_s) ** alpha - (t_s - Ttr_s) ** alpha + (t_s - tk_s) ** alpha) / alpha
    I_cur = (t_s - tk_s) ** alpha / alpha
    lhs_split = sp.expand(Mg_s * I_early + Me_s * (I_mid + I_cur))
    rhs_split = sp.expand(
        Me_s * (2 * (t_s - tk_s) ** alpha + tk_s ** alpha - t_s ** alpha) / alpha
        + (Mg_s - Me_s) * (tk_s ** alpha - (tk_s - Ttr_s) ** alpha - t_s ** alpha + (t_s - Ttr_s) ** alpha) / alpha
    )
    out["sym_11_history_aware_volterra_split"] = {
        "split_integral_identity_exact": bool(sp.simplify(lhs_split - rhs_split) == 0),
    }

    return out


def run_v0_blowup_numerical_counterexample(cfg_dict: dict) -> dict:
    """Numerically confirm the exact V0 unmodified-trigger blow-up counterexample."""
    a, b, c, alpha = cfg_dict["a"], cfg_dict["b"], cfg_dict["c"], cfg_dict["alpha"]
    E0 = np.array([0.0, 1.0 / b, 0.0], dtype=float)
    e0 = np.asarray(cfg_dict["e0"], dtype=float)
    y0 = E0 + e0

    cfg_v0 = ControlConfig(
        a=a, b=b, c=c, alpha=alpha,
        x0=tuple(E0), y0=tuple(y0),
        dt=cfg_dict["dt"], t_final=cfg_dict["t_final"],
        variant="V0_unmodified_trigger", solver="pece",
        lam=(2.0, 2.0, 2.0), k_gain=(2.0, 2.0, 2.0),
        sigma_trig=0.18, delta_0=0.025,
        gamma_ad=(1.0, 1.0, 1.0), mu_sigma=(0.20, 0.20, 0.20),
    )

    # Constant disturbance exactly balancing nominal F_e + u(0) so _0^C D_t^alpha e(t) == 0!
    u0 = compute_ideal_control(E0, y0, e0, np.zeros(3), np.asarray(cfg_v0.rho_init), cfg_v0)
    fe0 = financial_nominal_rhs(y0, a, b, c) - financial_nominal_rhs(E0, a, b, c)
    d_const = -(fe0 + u0)

    res_v0 = simulate_sync_control(
        cfg_v0,
        uncert_fn=lambda st: np.zeros(3),
        disturb_fn=lambda ti, dc=d_const: dc,
    )

    # Now apply V1_static_eu to the EXACT SAME counterexample disturbance d_const!
    cfg_v1 = replace(
        cfg_v0,
        variant="V1_static_eu",
        sigma_u=0.60,
        delta_u=0.15,
    )
    res_v1 = simulate_sync_control(
        cfg_v1,
        uncert_fn=lambda st: np.zeros(3),
        disturb_fn=lambda ti, dc=d_const: dc,
        rho_true_bound=np.abs(d_const),
    )

    return {
        "d_const": [round(float(v), 5) for v in d_const],
        "v0_metrics": res_v0["metrics"],
        "v1_metrics": res_v1["metrics"],
        "v0_traj": {"t": res_v0["t"], "e_norm": np.linalg.norm(res_v0["E"], axis=1), "s_norm": np.linalg.norm(res_v0["S"], axis=1), "rho_mean": np.mean(res_v0["RHO"], axis=1)},
        "v1_traj": {"t": res_v1["t"], "e_norm": np.linalg.norm(res_v1["E"], axis=1), "s_norm": np.linalg.norm(res_v1["S"], axis=1), "rho_mean": np.mean(res_v1["RHO"], axis=1)},
    }


def run_v1_cross_verification(cfg_dict: dict) -> dict:
    """Cross-verify V1_static_eu and V1_dynamic_eu across PECE & GL solvers and step refinement."""
    base = ControlConfig(
        a=cfg_dict["a"], b=cfg_dict["b"], c=cfg_dict["c"], alpha=cfg_dict["alpha"],
        x0=tuple(cfg_dict["x0"]), y0=tuple(cfg_dict["y0"]),
        t_final=cfg_dict["t_final"],
        lam=tuple(cfg_dict["lam"]), k_gain=tuple(cfg_dict["lam"]),  # M2: K = Lambda
        kappa_sw=tuple(cfg_dict["kappa_sw"]),
        eta_exp=tuple(cfg_dict["eta_exp"]),
        delta_sat=cfg_dict["delta_sat"],
        gamma_ad=tuple(cfg_dict["gamma_ad"]),
        mu_sigma=tuple(cfg_dict["mu_sigma"]),
        sigma_u=cfg_dict["sigma_u"],
        delta_u=cfg_dict["delta_u"],
        beta_aux=cfg_dict["beta_aux"],
        theta_dyn=cfg_dict["theta_dyn"],
        eta_init=cfg_dict["eta_init"],
    )

    # Known true component disturbance bound: |Delta f_hat_i| <= 2 * [0.08, 0.06, 0.08], |d_i| <= [0.15+0.96, 0.15+1.2, 0.15+1.08]
    rho_bound = np.array([0.16 + 0.15 + 0.96, 0.12 + 0.15 + 1.20, 0.16 + 0.15 + 1.08], dtype=float)

    solver_cross = {}
    saved_trajs = {}
    for variant in ["V1_static_eu", "V1_dynamic_eu"]:
        solver_cross[variant] = {}
        for solver in ["pece", "gl"]:
            c_run = replace(base, variant=variant, solver=solver, dt=0.005)
            r = simulate_sync_control(c_run, rho_true_bound=rho_bound)
            solver_cross[variant][solver] = r["metrics"]
            saved_trajs[f"{variant}_{solver}_t"] = r["t"]
            saved_trajs[f"{variant}_{solver}_e_norm"] = np.linalg.norm(r["E"], axis=1)
            saved_trajs[f"{variant}_{solver}_s_norm"] = np.linalg.norm(r["S"], axis=1)
            saved_trajs[f"{variant}_{solver}_V"] = r["V"]
            saved_trajs[f"{variant}_{solver}_V_env"] = r["V_env"]
            saved_trajs[f"{variant}_{solver}_rho_mean"] = np.mean(r["RHO"], axis=1)
            saved_trajs[f"{variant}_{solver}_eta"] = r["ETA"]
            saved_trajs[f"{variant}_{solver}_trig_t"] = r["trigger_times"]
            saved_trajs[f"{variant}_{solver}_iet"] = r["iet"]

        # Compare PECE vs GL trajectories on identical grid dt=0.005
        e_diff = float(np.max(np.abs(saved_trajs[f"{variant}_pece_e_norm"] - saved_trajs[f"{variant}_gl_e_norm"])))
        solver_cross[variant]["pece_vs_gl_max_e_norm_diff"] = round(e_diff, 5)

    # Step-size refinement study on V1_static_eu, V1_dynamic_eu, and delta_u=0 ablation (T=8.0s for fine dt=0.00125)
    step_refine = {"V1_static_eu": [], "V1_dynamic_eu": [], "V1_zero_deadband": []}
    for dt in cfg_dict["step_refinement_dts"]:
        for v_key, v_name, du_val in [
            ("V1_static_eu", "V1_static_eu", cfg_dict["delta_u"]),
            ("V1_dynamic_eu", "V1_dynamic_eu", cfg_dict["delta_u"]),
            ("V1_zero_deadband", "V1_static_eu", 0.0),
        ]:
            c_sr = replace(base, variant=v_name, solver="pece", dt=dt, t_final=8.0, delta_u=du_val)
            r_sr = simulate_sync_control(c_sr, rho_true_bound=rho_bound)
            m = r_sr["metrics"]
            step_refine[v_key].append(
                {
                    "dt": dt,
                    "n_triggers": m["n_triggers"],
                    "min_iet": round(m["min_iet"], 6),
                    "min_iet_over_dt": round(m["min_iet_over_dt"], 2),
                    "mean_iet": round(m["mean_iet"], 5),
                    "ss_rmse_e": round(m["ss_rmse_e"], 5),
                    "lyapunov_envelope_holds": m["lyapunov_envelope_holds"],
                }
            )

    return {"solver_cross_verification": solver_cross, "step_refinement": step_refine, "trajs": saved_trajs}


def run_tradeoff_sweeps(cfg_all: dict) -> dict:
    """Verify theoretical scaling of T_min vs (delta_u, alpha) and optimal leakage mu."""
    c0 = cfg_all["v1_cross_verification"]
    rho_bound = np.array([0.16 + 0.15 + 0.96, 0.12 + 0.15 + 1.20, 0.16 + 0.15 + 1.08], dtype=float)
    base = ControlConfig(
        a=c0["a"], b=c0["b"], c=c0["c"], alpha=c0["alpha"],
        x0=tuple(c0["x0"]), y0=tuple(c0["y0"]),
        dt=0.005, t_final=10.0, variant="V1_static_eu", solver="pece",
        lam=tuple(c0["lam"]), k_gain=tuple(c0["lam"]),
        kappa_sw=tuple(c0["kappa_sw"]), eta_exp=tuple(c0["eta_exp"]),
        delta_sat=c0["delta_sat"], gamma_ad=tuple(c0["gamma_ad"]),
        mu_sigma=tuple(c0["mu_sigma"]), sigma_u=c0["sigma_u"], delta_u=c0["delta_u"],
    )

    # 1. Non-Zeno scaling across delta_u and alpha
    nonzeno_grid = []
    for al in cfg_all["nonzeno_scaling_alpha"]:
        for du in cfg_all["nonzeno_scaling_delta_u"]:
            r = simulate_sync_control(replace(base, alpha=al, delta_u=du), rho_true_bound=rho_bound)
            m = r["metrics"]
            nonzeno_grid.append(
                {
                    "alpha": al,
                    "delta_u": du,
                    "n_triggers": m["n_triggers"],
                    "min_iet": round(m["min_iet"], 6),
                    "min_iet_over_dt": round(m["min_iet_over_dt"], 2),
                    "mean_iet": round(m["mean_iet"], 5),
                    "ss_rmse_e": round(m["ss_rmse_e"], 5),
                    "ss_max_s": round(m["ss_max_s"], 5),
                    "lyapunov_envelope_holds": m["lyapunov_envelope_holds"],
                }
            )

    # 2. Leakage mu trade-off sweep
    leakage_sweep = []
    for mu_val in cfg_all["leakage_tradeoff_mu"]:
        r = simulate_sync_control(
            replace(base, t_final=14.0, mu_sigma=(mu_val, mu_val, mu_val)),
            rho_true_bound=rho_bound,
        )
        m = r["metrics"]
        leakage_sweep.append(
            {
                "mu": mu_val,
                "n_triggers": m["n_triggers"],
                "ss_rmse_e": round(m["ss_rmse_e"], 5),
                "ss_max_s": round(m["ss_max_s"], 5),
                "final_rho_mean": round(m["final_rho_mean"], 4),
                "theoretical_s_uub": m["theoretical_s_uub"],
                "lyapunov_envelope_holds": m["lyapunov_envelope_holds"],
            }
        )

    return {"nonzeno_delta_u_alpha_grid": nonzeno_grid, "leakage_mu_sweep": leakage_sweep}


def run_conservatism_and_high_disturbance_study(cfg_dict: dict) -> dict:
    """Section [6/6]: Dual-bound conservatism audit, effective-attractor T_min,
    high-disturbance adaptive gain benchmark (PECE + GL), and Corollary 1 ideal limit.
    """
    base = ControlConfig(
        a=cfg_dict["a"], b=cfg_dict["b"], c=cfg_dict["c"], alpha=cfg_dict["alpha"],
        x0=tuple(cfg_dict["x0"]), y0=tuple(cfg_dict["y0"]),
        dt=0.005, t_final=cfg_dict["t_final"],
        lam=tuple(cfg_dict["lam"]), k_gain=tuple(cfg_dict["lam"]),
        kappa_sw=tuple(cfg_dict["kappa_sw"]), eta_exp=tuple(cfg_dict["eta_exp"]),
        delta_sat=cfg_dict["delta_sat"], gamma_ad=tuple(cfg_dict["gamma_ad"]),
        mu_sigma=tuple(cfg_dict["mu_sigma"]), sigma_u=cfg_dict["sigma_u"],
        delta_u=cfg_dict["delta_u"], beta_aux=cfg_dict["beta_aux"],
        theta_dyn=cfg_dict["theta_dyn"], eta_init=cfg_dict["eta_init"],
    )

    rho_glob = np.array([0.16 + 0.15 + 0.96, 0.12 + 0.15 + 1.20, 0.16 + 0.15 + 1.08], dtype=float)
    rho_asymp_glob = np.array([0.16 + 0.15, 0.12 + 0.15, 0.16 + 0.15], dtype=float)

    # 1. Exact Dual-Bound Conservatism Audit + Effective-Attractor T_min on PECE runs
    conserv_audit = {}
    for variant in ["V1_static_eu", "V1_dynamic_eu"]:
        c_run = replace(base, variant=variant, solver="pece")
        r = simulate_sync_control(c_run, rho_true_bound=rho_glob)
        t_arr = r["t"]
        post_idx = int(np.searchsorted(t_arr, 9.0))  # post-burst effective attractor [9, 12]
        rho_local_actual = np.max(np.abs(r["DIST_ACT"][post_idx:]), axis=0)
        emp_post_s = float(np.max(np.linalg.norm(r["S"][post_idx:], axis=1)))
        emp_post_e = float(np.max(np.linalg.norm(r["E"][post_idx:], axis=1)))
        emp_ss_s = float(r["metrics"]["ss_max_s"])
        emp_min_iet = float(r["metrics"]["min_iet"])
        tt_v = r["trigger_times"]
        iet_v = r["iet"]
        post_mask = tt_v[:-1] >= 9.0
        emp_post_min_iet = float(np.min(iet_v[post_mask])) if np.any(post_mask) else float("inf")

        b_glob = compute_dual_uub_bounds(c_run, rho_glob)
        b_asymp = compute_dual_uub_bounds(c_run, rho_asymp_glob)
        b_loc = compute_dual_uub_bounds(c_run, rho_local_actual)

        tmin_transient = compute_volterra_t_min_bound(
            c_run, r["X"], r["Y"], r["E"], r["S"], r["RHO"], r["DIST_ACT"], r["U"], start_idx=0
        )
        tmin_attractor = compute_volterra_t_min_bound(
            c_run, r["X"], r["Y"], r["E"], r["S"], r["RHO"], r["DIST_ACT"], r["U"], start_idx=post_idx
        )

        conserv_audit[variant] = {
            "empirical_ss_max_s": round(emp_ss_s, 5),
            "empirical_post_burst_max_s": round(emp_post_s, 5),
            "empirical_post_burst_max_e": round(emp_post_e, 5),
            "empirical_min_iet": round(emp_min_iet, 5),
            "empirical_post_burst_min_iet": round(emp_post_min_iet, 5),
            "rho_local_post_burst_max": [round(float(v), 4) for v in rho_local_actual],
            "bounds_global_transient_rho": {
                **b_glob,
                "conservatism_ratio_vs_post_burst": round(b_glob["s_uub_dual"] / emp_post_s, 2),
                "e_conservatism_ratio_vs_post_burst": round(b_glob["e_uub_dual"] / emp_post_e, 2),
            },
            "bounds_asymptotic_global_rho": {
                **b_asymp,
                "conservatism_ratio_vs_post_burst": round(b_asymp["s_uub_dual"] / emp_post_s, 2),
                "orig_ratio_vs_post_burst": round(b_asymp["s_uub_composite_orig"] / emp_post_s, 2),
                "e_conservatism_ratio_vs_post_burst": round(b_asymp["e_uub_dual"] / emp_post_e, 2),
                "e_orig_ratio_vs_post_burst": round(b_asymp["e_uub_single"] / emp_post_e, 2),
            },
            "bounds_effective_attractor_rho": {
                **b_loc,
                "conservatism_ratio_vs_post_burst": round(b_loc["s_uub_dual"] / emp_post_s, 2),
                "e_conservatism_ratio_vs_post_burst": round(b_loc["e_uub_dual"] / emp_post_e, 2),
            },
            "t_min_global_transient": tmin_transient,
            "t_min_effective_attractor": tmin_attractor,
        }

    # 1b. Canonical Section 5.3 operating point (a=3.0, b=0.1, c=1.0, alpha=0.88, gamma=2.0) dual-bound & history-aware check
    c_canon = replace(base, a=3.0, b=0.1, c=1.0, alpha=0.88, gamma_ad=(2.0, 2.0, 2.0), t_final=25.0, variant="V1_dynamic_eu", solver="pece")
    r_can = simulate_sync_control(c_canon, rho_true_bound=rho_glob)
    post_can_idx = int(np.searchsorted(r_can["t"], 15.0))
    emp_can_s = float(np.max(np.linalg.norm(r_can["S"][post_can_idx:], axis=1)))
    emp_can_e = float(np.max(np.linalg.norm(r_can["E"][post_can_idx:], axis=1)))
    rho_can_loc = np.max(np.abs(r_can["DIST_ACT"][post_can_idx:]), axis=0)
    b_can_asymp = compute_dual_uub_bounds(c_canon, rho_asymp_glob)
    b_can_loc = compute_dual_uub_bounds(c_canon, rho_can_loc)
    tmin_can_glob = compute_volterra_t_min_bound(c_canon, r_can["X"], r_can["Y"], r_can["E"], r_can["S"], r_can["RHO"], r_can["DIST_ACT"], r_can["U"], start_idx=0)
    tmin_can_post = compute_volterra_t_min_bound(c_canon, r_can["X"], r_can["Y"], r_can["E"], r_can["S"], r_can["RHO"], r_can["DIST_ACT"], r_can["U"], start_idx=post_can_idx)
    conserv_audit["canonical_a3_al088_dynamic"] = {
        "empirical_post_burst_max_s": round(emp_can_s, 5),
        "empirical_post_burst_max_e": round(emp_can_e, 5),
        "bounds_asymptotic_global_rho": {
            **b_can_asymp,
            "s_ratio": round(b_can_asymp["s_uub_dual"] / emp_can_s, 2),
            "e_ratio": round(b_can_asymp["e_uub_dual"] / emp_can_e, 2),
        },
        "bounds_effective_attractor_rho": {
            **b_can_loc,
            "s_ratio": round(b_can_loc["s_uub_dual"] / emp_can_s, 2),
            "e_ratio": round(b_can_loc["e_uub_dual"] / emp_can_e, 2),
        },
        "t_min_global_transient": tmin_can_glob,
        "t_min_effective_attractor": tmin_can_post,
    }

    # 2. High-Disturbance Adaptive Gain Benchmark (persistent large disturbance rho_inf = [2.0, 2.0, 2.0] >> kappa = 0.35)
    #    Cross-verified across BOTH PECE and GL for (gamma, mu) in [(1.0, 0.15), (5.0, 0.50), (20.0, 1.00)]
    def high_disturb(ti: float) -> np.ndarray:
        return np.array(
            [
                1.84 * math.sin(1.3 * ti + 0.2),
                -1.88 * math.cos(1.1 * ti),
                1.84 * math.sin(1.7 * ti - 0.3),
            ],
            dtype=float,
        )

    rho_high = np.array([2.0, 2.0, 2.0], dtype=float)
    high_dist_bench = []
    for gam_val, mu_val in [(1.0, 0.15), (5.0, 0.50), (20.0, 1.00)]:
        row = {"gamma": gam_val, "mu": mu_val}
        for slv in ["pece", "gl"]:
            c_hd = replace(
                base,
                variant="V1_dynamic_eu",
                solver=slv,
                dt=0.005,
                t_final=12.0,
                gamma_ad=(gam_val, gam_val, gam_val),
                mu_sigma=(mu_val, mu_val, mu_val),
            )
            r_hd = simulate_sync_control(c_hd, disturb_fn=high_disturb, rho_true_bound=rho_high)
            db_hd = compute_dual_uub_bounds(c_hd, rho_high)
            m = r_hd["metrics"]
            row[slv] = {
                "n_triggers": m["n_triggers"],
                "min_iet": round(m["min_iet"], 5),
                "ss_rmse_e": round(m["ss_rmse_e"], 5),
                "ss_max_s": round(m["ss_max_s"], 5),
                "final_rho_mean": round(m["final_rho_mean"], 4),
                "lyapunov_envelope_holds": m["lyapunov_envelope_holds"],
                "s_uub_composite_opt": db_hd["s_uub_composite_opt"],
                "s_uub_decoupled_iter": db_hd["s_uub_decoupled_iter"],
                "s_uub_dual": db_hd["s_uub_dual"],
            }
        high_dist_bench.append(row)

    # 3. Corollary 1 Ideal Limit Check: zero leakage, tiny boundary layer, zero deadband on vanishing vs persistent disturbance
    def vanishing_disturb(ti: float) -> np.ndarray:
        return np.exp(-0.6 * ti) * np.array([0.8 * math.sin(1.7 * ti), -0.8 * math.cos(1.3 * ti), 0.8 * math.sin(2.1 * ti)])

    cor1_res = {}
    for label, d_fn, u_scale, du_val, mu_val, del_val in [
        ("ideal_vanishing_disturb_no_deadband", vanishing_disturb, 0.0, 0.0, 0.0, 0.005),
        ("persistent_disturb_no_deadband", default_disturbance, 1.0, 0.0, 0.0, 0.005),
        ("persistent_disturb_with_V1_dynamic", default_disturbance, 1.0, cfg_dict["delta_u"], cfg_dict["mu_sigma"][0], cfg_dict["delta_sat"]),
    ]:
        c_cor = replace(
            base,
            variant="V1_dynamic_eu" if du_val > 0 else "V1_static_eu",
            solver="pece",
            dt=0.005,
            t_final=12.0,
            delta_u=du_val,
            mu_sigma=(mu_val, mu_val, mu_val) if mu_val > 0 else (1e-9, 1e-9, 1e-9),
            delta_sat=del_val,
        )
        r_cor = simulate_sync_control(
            c_cor,
            uncert_fn=lambda st, sc=u_scale: default_uncertainty(st, sc),
            disturb_fn=d_fn,
        )
        m = r_cor["metrics"]
        cor1_res[label] = {
            "n_triggers": m["n_triggers"],
            "min_iet": round(m["min_iet"], 6),
            "min_iet_over_dt": round(m["min_iet_over_dt"], 2),
            "ss_rmse_e": round(m["ss_rmse_e"], 6),
            "post_burst_max_e": round(m["post_burst_max_e"], 6),
            "post_burst_max_s": round(m["post_burst_max_s"], 6),
        }

    return {
        "dual_bound_conservatism_audit": conserv_audit,
        "high_disturbance_adaptive_benchmark": high_dist_bench,
        "corollary1_ideal_limit_check": cor1_res,
    }


def main():
    t0 = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg_all = json.load(f)

    print("=== [1/6] RUNNING SYMPY SYMBOLIC PROOFS & ALGEBRAIC COUNTEREXAMPLES ===")
    sym_res = run_symbolic_verifications()
    print(json.dumps(sym_res, indent=2))

    print("\n=== [2/6] BENCHMARKING PECE & GL SOLVERS AGAINST EXACT MPMATH MITTAG-LEFFLER ===")
    sb = cfg_all["solver_benchmark"]
    bench_res = benchmark_solvers(alpha=sb["alpha"], lam=sb["lam"], t_final=sb["t_final"])
    print(json.dumps(bench_res, indent=2))

    print("\n=== [3/6] NUMERICAL VERIFICATION OF V0 UNMODIFIED-TRIGGER BLOW-UP COUNTEREXAMPLE ===")
    ce_res = run_v0_blowup_numerical_counterexample(cfg_all["counterexample_v0_blowup"])
    print("Constant balancing disturbance d_const:", ce_res["d_const"])
    print("V0 unmodified_trigger:", json.dumps(ce_res["v0_metrics"], indent=2))
    print("V1 static_eu    :", json.dumps(ce_res["v1_metrics"], indent=2))

    print("\n=== [4/6] INDEPENDENT PECE vs GL CROSS-VERIFICATION & STEP REFINEMENT (V1 STATIC & DYNAMIC) ===")
    v1_res = run_v1_cross_verification(cfg_all["v1_cross_verification"])
    print("Solver Cross-Verification:", json.dumps(v1_res["solver_cross_verification"], indent=2))
    print("Step-Size Refinement:", json.dumps(v1_res["step_refinement"], indent=2))

    print("\n=== [5/6] THEORETICAL TRADE-OFF SWEEPS (delta_u x alpha AND leakage mu) ===")
    sw_res = run_tradeoff_sweeps(cfg_all)
    print("Leakage mu sweep:", json.dumps(sw_res["leakage_mu_sweep"], indent=2))
    print("Non-Zeno (delta_u, alpha) sample (alpha=0.95):",
          json.dumps([r for r in sw_res["nonzeno_delta_u_alpha_grid"] if r["alpha"] == 0.95], indent=2))

    print("\n=== [6/6] DUAL-BOUND CONSERVATISM AUDIT, HIGH-DISTURBANCE ADAPTIVE BENCHMARK & COROLLARY 1 ===")
    cons_res = run_conservatism_and_high_disturbance_study(cfg_all["v1_cross_verification"])
    print(json.dumps(cons_res, indent=2))

    elapsed = round(time.time() - t0, 2)
    summary = {
        "experiment_id": cfg_all["experiment_id"] + "-v2",
        "runtime_seconds": elapsed,
        "symbolic_verifications": sym_res,
        "solver_benchmark": bench_res,
        "counterexample_v0_blowup": {
            "d_const": ce_res["d_const"],
            "v0_metrics": ce_res["v0_metrics"],
            "v1_metrics": ce_res["v1_metrics"],
        },
        "v1_solver_cross_verification": v1_res["solver_cross_verification"],
        "v1_step_refinement": v1_res["step_refinement"],
        "tradeoff_sweeps": sw_res,
        "conservatism_and_high_disturbance": cons_res,
    }

    json_out = os.path.join(RES_DIR, "exp01_phase1_verification.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    npz_payload = dict(v1_res["trajs"])
    for prefix, d_tr in [("ce_v0", ce_res["v0_traj"]), ("ce_v1", ce_res["v1_traj"])]:
        for k, arr in d_tr.items():
            npz_payload[f"{prefix}_{k}"] = arr
    npz_out = os.path.join(RES_DIR, "exp01_phase1_trajectories.npz")
    np.savez_compressed(npz_out, **npz_payload)

    print(f"\nCOMPLETED EXP-P1-01-v2 in {elapsed:.2f}s -> saved {json_out} and {npz_out}")


if __name__ == "__main__":
    main()
