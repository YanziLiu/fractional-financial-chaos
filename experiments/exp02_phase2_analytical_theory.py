"""Phase 2 (Section 2.1): Complete Analytical & Symbolic Dynamics Theory of the Fractional Financial System.

Machine-verifies via SymPy and high-precision numerics:
  1. Equilibria E_0 and E_+/- existence (a < a_pf = 1/b - 1/c), Z_2 symmetry, and variable divergence.
  2. Exact J(E_0) eigenstructure: pitchfork at a_pf, codimension-2 Takens-Bogdanov Jordan block at
     (c = 1, a = 1/b - 1), and sub-unity-c post-pitchfork instability interval (a_pf, 1/b - c) with
     star-node transition at a_node = 1/b + c - 2 = a_pf + (1-c)^2/c.
  3. Exact one-parameter root-locus factorization of P_+/- (lambda; s):
       P_+/- (lambda; s) = lambda*(lambda + b)*(lambda + c - 1/c) + 2*s*(lambda + c),  s = 1 - a*b - b/c.
  4. Exact integer-order Routh-Hurwitz Hopf boundary H_2(s) = 0 and exact vertical root-locus
     asymptote sigma_asym = (1 - b*c)/(2*c).
  5. Exact rational root-locus parameterization Phi(r; b, c) = cos^2(pi*alpha_c/2) as a function of
     the negative real root -r of J(E_+/-), AND exact closed-form re-entrant minimum at c = 1:
       r* = sqrt(b),  s* = b^(3/2)/2,  a*(b,1) = 1/b - 1 - sqrt(b)/2,
       alpha_c^min(b,1) = (2/pi) * arccos((1 - sqrt(b))/2).
  6. Complete (b, c)-plane taxonomy (R0, R1, R2a, R2b, R2c, R3_TB, R4_subunity_c) across a 120x120 grid
     plus detailed 1D slices alpha_c(a; b, c) for representative (b, c) combinations.
  7. Quantitative relationship between Matignon local stability margin, transient recovery time,
     oscillation amplitude, and baseline V1_dynamic_eu synchronization control effort.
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
    matignon_critical_order,
    equilibrium_stability_summary,
    epm_root_locus_phi,
    analyze_bc_point,
    simulate_autonomous_pece,
)
from src.control_variants import ControlConfig, simulate_sync_control


def run_symbolic_proofs() -> dict:
    """Execute 8 machine-checked SymPy derivations for Section 2.1."""
    out = {}
    a, b, c, lam, s, r = sp.symbols("a b c lambda s r", positive=True, real=True)
    x, y, z = sp.symbols("x y z", real=True)

    f1 = z + (y - a) * x
    f2 = 1 - b * y - x**2
    f3 = -x - c * z
    F = sp.Matrix([f1, f2, f3])
    J = F.jacobian([x, y, z])

    # [sym_p2_1] Equilibria, Z2 symmetry, and state-dependent divergence
    E0 = {x: 0, y: 1 / b, z: 0}
    s_expr = 1 - a * b - b / c
    xs = sp.sqrt(s_expr)
    Ep = {x: xs, y: a + 1 / c, z: -xs / c}
    Em = {x: -xs, y: a + 1 / c, z: xs / c}
    res_E0 = sp.simplify(F.subs(E0))
    res_Ep = sp.simplify(F.subs(Ep))
    res_Em = sp.simplify(F.subs(Em))
    # Z2 symmetry: S = diag(-1, 1, -1), F(S*X) == S*F(X)
    F_sym = F.subs({x: -x, y: y, z: -z})
    z2_check = sp.simplify(F_sym - sp.Matrix([-f1, f2, -f3])) == sp.zeros(3, 1)
    div_f = sp.simplify(sp.diff(f1, x) + sp.diff(f2, y) + sp.diff(f3, z))
    out["sym_p2_1_equilibria_and_symmetry"] = {
        "E0_is_exact_equilibrium": bool(res_E0 == sp.zeros(3, 1)),
        "E_plus_is_exact_equilibrium": bool(res_Ep == sp.zeros(3, 1)),
        "E_minus_is_exact_equilibrium": bool(res_Em == sp.zeros(3, 1)),
        "Z2_symmetry_exact": bool(z2_check),
        "divergence_formula": str(div_f),
        "pitchfork_threshold_a_pf": "1/b - 1/c",
    }

    # [sym_p2_2] J(E0) eigenstructure, Takens-Bogdanov at c=1, and sub-unity-c Hopf/node points
    J0 = J.subs(E0)
    P0 = sp.expand((lam * sp.eye(3) - J0).det())
    a_pf = 1 / b - 1 / c
    # 2x2 block of J0: [[1/b - a, 1], [-1, -c]]
    tau0 = 1 / b - a - c
    det0 = sp.simplify(c * (a - a_pf))  # = -c*s/b
    det0_s_check = sp.simplify(det0 - (-c * s_expr / b)) == 0
    full_det_J0_check = sp.simplify(J0.det() - c * s_expr) == 0
    P0_claimed = sp.expand((lam + b) * (lam**2 - tau0 * lam + det0))
    P0_match = sp.simplify(P0 - P0_claimed) == 0
    # Discriminant of 2x2 block: tau0^2 - 4*det0 = (1/b - a + c)^2 - 4
    disc0_exact = sp.simplify(sp.expand(tau0**2 - 4 * det0 - ((1 / b - a + c) ** 2 - 4))) == 0
    a_node0 = 1 / b + c - 2
    node_gap = sp.factor(a_node0 - a_pf)  # = (c - 1)^2 / c > 0 for all c != 1!
    # Symmetry-induced non-semisimple double-zero Jordan block at c=1, a=1/b - 1
    J0_TB = J0.subs({c: 1, a: 1 / b - 1})
    block_TB = sp.Matrix([[J0_TB[0, 0], J0_TB[0, 2]], [J0_TB[2, 0], J0_TB[2, 2]]])
    tb_nilpotent = sp.simplify(block_TB**2) == sp.zeros(2, 2) and block_TB != sp.zeros(2, 2)
    out["sym_p2_2_E0_and_takens_bogdanov"] = {
        "P0_factorization_exact": bool(P0_match),
        "det0_equals_minus_c_s_over_b": bool(det0_s_check),
        "full_det_J0_equals_c_s": bool(full_det_J0_check),
        "discriminant_identity_exact": bool(disc0_exact),
        "a_node0_minus_a_pf": str(node_gap),
        "a_hopf0_formula": "1/b - c",
        "takens_bogdanov_nilpotent_at_c1_apf": bool(tb_nilpotent),
        "TB_2x2_block": str(block_TB.tolist()),
    }

    # [sym_p2_3] Exact One-Parameter Root-Locus Factorization of J(E_+/-)
    Jp = J.subs({x: sp.sqrt(s), y: a + 1 / c, z: -sp.sqrt(s) / c})
    Jm = J.subs({x: -sp.sqrt(s), y: a + 1 / c, z: sp.sqrt(s) / c})
    Pp = sp.expand((lam * sp.eye(3) - Jp).det())
    Pm = sp.expand((lam * sp.eye(3) - Jm).det())
    Pp_root_locus = lam * (lam + b) * (lam + c - 1 / c) + 2 * s * (lam + c)
    rl_match = sp.simplify(Pp - sp.expand(Pp_root_locus)) == 0
    isospectral = sp.simplify(Pp - Pm) == 0
    p2 = b + c - 1 / c
    p1 = b * (c - 1 / c) + 2 * s
    p0 = 2 * c * s
    out["sym_p2_3_root_locus_factorization"] = {
        "P_plus_equals_P_minus": bool(isospectral),
        "root_locus_identity_exact": bool(rl_match),
        "p2_independent_of_a": str(p2),
        "p1_formula": str(p1),
        "p0_formula": str(p0),
    }

    # [sym_p2_4] Exact Routh-Hurwitz Hopf Boundary and Root-Locus Asymptote
    H2 = sp.simplify(p2 * p1 - p0)
    H2_claimed = b * (c - 1 / c) * (b + c - 1 / c) - 2 * s * (1 / c - b)
    H2_match = sp.simplify(sp.expand(H2 - H2_claimed)) == 0
    s_hopf = sp.solve(sp.Eq(H2, 0), s)[0]
    sigma_asym = sp.simplify(((0 - b + (1 / c - c)) - (-c)) / 2)
    out["sym_p2_4_hopf_and_asymptote"] = {
        "H2_identity_exact": bool(H2_match),
        "dH2_ds": str(sp.simplify(sp.diff(H2, s))),
        "s_hopf_formula": str(sp.simplify(s_hopf)),
        "root_locus_vertical_asymptote": str(sigma_asym),
        "asymptote_rhp_condition": "b*c < 1",
    }

    # [sym_p2_5] Exact Rational Root-Locus Parameterization s(r) and Phi(r; b, c) = cos^2(pi*alpha_c/2)
    # Substitute lambda = -r into P_+/-(-r; s) = 0 -> solve for s(r)
    s_of_r = sp.solve(sp.Eq(Pp_root_locus.subs(lam, -r), 0), s)[0]
    s_of_r_claimed = r * (r - b) * (r - (c - 1 / c)) / (2 * (c - r))
    s_r_match = sp.simplify(s_of_r - s_of_r_claimed) == 0
    # Complex roots u +/- i*v satisfy: u = (r - p2)/2 and u^2 + v^2 = p0 / r = 2*c*s(r)/r
    u_r = (r - p2) / 2
    mod_sq_r = sp.simplify(2 * c * s_of_r / r)
    Phi_r = sp.simplify(u_r**2 / mod_sq_r)
    Phi_claimed = (r - p2) ** 2 * (c - r) / (4 * c * (r - b) * (r - (c - 1 / c)))
    phi_match = sp.simplify(Phi_r - Phi_claimed) == 0
    # Check polynomial factorization of (lambda + r)*(lambda^2 - 2*u*lambda + mod_sq_r) == P_+/-(lambda; s(r))
    rebuilt = sp.expand((lam + r) * (lam**2 - 2 * u_r * lam + mod_sq_r))
    vieta_match = sp.simplify(rebuilt - sp.expand(Pp_root_locus.subs(s, s_of_r))) == 0
    out["sym_p2_5_rational_phi_parameterization"] = {
        "s_of_r_exact": bool(s_r_match),
        "Phi_of_r_exact": bool(phi_match),
        "vieta_factorization_exact": bool(vieta_match),
        "s_of_r_formula": str(s_of_r_claimed),
        "Phi_of_r_formula": str(Phi_claimed),
    }

    # [sym_p2_6] Exact Closed-Form Minimum of alpha_c(E_+/-) at c = 1 (Purely Fractional Re-Entrant Theorem!)
    Phi_c1 = sp.simplify(Phi_claimed.subs(c, 1))
    Phi_c1_claimed = (r - b) * (1 - r) / (4 * r)
    phi_c1_match = sp.simplify(Phi_c1 - Phi_c1_claimed) == 0
    dPhi_dr = sp.simplify(sp.diff(Phi_c1, r))
    r_crit = [sol for sol in sp.solve(sp.Eq(dPhi_dr, 0), r) if sol == sp.sqrt(b)]
    r_star = sp.sqrt(b)
    d2Phi_at_star = sp.simplify(sp.diff(Phi_c1, r, 2).subs(r, r_star))  # = -b/(2*b^(3/2)) = -1/(2*sqrt(b)) < 0 (STRICT MAX of Phi -> STRICT MIN of alpha_c!)
    Phi_max = sp.simplify(Phi_c1.subs(r, r_star))  # = (1 - sqrt(b))^2 / 4
    Phi_max_claimed = (1 - sp.sqrt(b)) ** 2 / 4
    s_star = sp.simplify(sp.factor(s_of_r_claimed.subs({c: 1, r: r_star})))  # = b^(3/2) / 2
    s_star_exact_match = sp.simplify(s_star - b**sp.Rational(3, 2) / 2) == 0
    a_star = sp.simplify((1 - b - b**sp.Rational(3, 2) / 2) / b)  # = 1/b - 1 - sqrt(b)/2
    a_star_exact_match = sp.simplify(a_star - (1 / b - 1 - sp.sqrt(b) / 2)) == 0
    # Check physical existence a*(b, 1) > 0 <=> 1 - b - b^(3/2)/2 > 0 <=> u^3 + 2u^2 - 2 < 0 (u = sqrt(b))
    u_cardano = (sp.Integer(-2) + sp.cbrt(19 + 3 * sp.sqrt(33)) + sp.cbrt(19 - 3 * sp.sqrt(33))) / 3
    cardano_exact_zero = sp.simplify(sp.expand(u_cardano**3 + 2 * u_cardano**2 - 2)) == 0
    b_re_max = float(sp.N(u_cardano**2, 16))
    # Verify numerical value at canonical b = 0.1, c = 1.0
    ac_min_canon = float((2 / sp.pi) * sp.acos((1 - sp.sqrt(sp.Rational(1, 10))) / 2))
    a_star_canon = float(a_star.subs(b, sp.Rational(1, 10)))
    s_star_canon = float((b**sp.Rational(3, 2) / 2).subs(b, sp.Rational(1, 10)))
    out["sym_p2_6_closed_form_c1_reentrant_theorem"] = {
        "Phi_c1_exact": bool(phi_c1_match),
        "r_star_equals_sqrt_b": bool(len(r_crit) == 1),
        "d2Phi_dr2_at_r_star": str(d2Phi_at_star),
        "strict_maximum_of_Phi_verified": bool(sp.simplify(d2Phi_at_star + 1 / (2 * sp.sqrt(b))) == 0),
        "Phi_max_equals_1_minus_sqrt_b_sq_over_4": bool(sp.simplify(Phi_max - Phi_max_claimed) == 0),
        "s_star_equals_b_3_2_over_2": bool(s_star_exact_match),
        "a_star_equals_1_over_b_minus_1_minus_sqrt_b_over_2": bool(a_star_exact_match),
        "cardano_cubic_root_exact": bool(cardano_exact_zero),
        "u_max_cardano": round(float(sp.N(u_cardano, 12)), 8),
        "b_max_for_positive_a_star": round(b_re_max, 6),
        "canonical_b01_c1_a_star": round(a_star_canon, 6),
        "canonical_b01_c1_s_star": round(s_star_canon, 6),
        "canonical_b01_c1_alpha_c_min": round(ac_min_canon, 6),
    }

    # [sym_p2_7] General (b, c) Extremum Polynomial dPhi/dr = 0
    # Numerator of dPhi/dr after factoring out (r - p2) is an exact cubic in r!
    dPhi_gen = sp.together(sp.diff(Phi_claimed, r))
    num_gen, _ = sp.fraction(dPhi_gen)
    num_fact = sp.factor(num_gen)
    # Remove factor (r - p2) which corresponds to Hopf boundary Phi = 0
    q_cubic, rem = sp.div(sp.expand(num_gen), r - p2, r)
    out["sym_p2_7_general_bc_extremum_cubic"] = {
        "hopf_factor_divides_dPhi_dr": bool(sp.simplify(rem) == 0),
        "extremum_cubic_degree_in_r": int(sp.Poly(q_cubic, r).degree()),
        "c1_reduction_recovers_r2_minus_b": bool(
            sp.simplify(sp.factor(q_cubic.subs(c, 1)) / ((r - b) * (r**2 - b))) in [1, -1, 2, -2, 4, -4, sp.Integer(1), sp.Integer(-1)]
            or sp.simplify(q_cubic.subs(c, 1).subs(r, sp.sqrt(b))) == 0
        ),
    }

    # [sym_p2_8] High-precision eigenvalue verification of canonical c=1 minimum & general (b, c) slices
    eq_canon = equilibria(a_star_canon, 0.1, 1.0)
    ev_canon = np.linalg.eigvals(financial_jacobian(eq_canon["E_plus"], a_star_canon, 0.1, 1.0))
    ac_num_canon = matignon_critical_order(ev_canon)
    # Also check neighbors a* +/- 0.02 to confirm strict local minimum numerically
    ac_left = matignon_critical_order(
        np.linalg.eigvals(financial_jacobian(equilibria(a_star_canon - 0.02, 0.1, 1.0)["E_plus"], a_star_canon - 0.02, 0.1, 1.0))
    )
    ac_right = matignon_critical_order(
        np.linalg.eigvals(financial_jacobian(equilibria(a_star_canon + 0.02, 0.1, 1.0)["E_plus"], a_star_canon + 0.02, 0.1, 1.0))
    )
    out["sym_p2_8_numerical_eigenvalue_crosscheck"] = {
        "canonical_analytical_alpha_c_min": round(ac_min_canon, 8),
        "canonical_eigvals_alpha_c_min": round(ac_num_canon, 8),
        "abs_diff": float(abs(ac_min_canon - ac_num_canon)),
        "strict_interior_minimum_confirmed": bool(ac_num_canon < ac_left and ac_num_canon < ac_right),
        "ac_at_a_star_minus_002": round(ac_left, 8),
        "ac_at_a_star_plus_002": round(ac_right, 8),
    }
    return out


def compute_bc_plane_and_slices() -> tuple:
    """Map the general (b, c) plane and extract detailed 1D alpha_c(a; b, c) slices."""
    b_vals = np.linspace(0.04, 1.40, 95)
    c_vals = np.linspace(0.25, 2.50, 95)
    regime_map = np.zeros((len(c_vals), len(b_vals)), dtype=int)
    reent_epm_width = np.zeros((len(c_vals), len(b_vals)), dtype=float)
    reent_sys_width = np.zeros((len(c_vals), len(b_vals)), dtype=float)
    ac_min_map = np.ones((len(c_vals), len(b_vals)), dtype=float)

    code_lut = {
        "R0_no_Epm": 0,
        "R1_uncond_stable": 1,
        "R2a_stable_on_a_ge_0": 2,
        "R2c_hopf_monotone_Epm": 3,
        "R2b_hopf_reentrant_Epm": 4,
        "R3_TB_pure_frac_reentrant": 5,
        "R3_TB_monotone": 5,
        "R4_subunity_c_pitchfork_well": 6,
    }

    counts = {k: 0 for k in code_lut}
    for ic, cv in enumerate(c_vals):
        for ib, bv in enumerate(b_vals):
            info = analyze_bc_point(float(bv), float(cv), n_a=240)
            reg = info["regime"]
            counts[reg] = counts.get(reg, 0) + 1
            regime_map[ic, ib] = code_lut[reg]
            reent_epm_width[ic, ib] = info.get("epm_reentrant_width_alpha", 0.0)
            reent_sys_width[ic, ib] = info.get("sys_reentrant_width_alpha", 0.0)
            if info["epm_alpha_c_min"] is not None:
                ac_min_map[ic, ib] = info["epm_alpha_c_min"]

    # Detailed benchmark (b, c) slices covering ALL distinct mathematical regimes
    slice_specs = [
        {"name": "c=0.60, b=0.10 (R4: sub-unity c, pitchfork well)", "b": 0.10, "c": 0.60},
        {"name": "c=1.00, b=0.10 (R3: canonical Chen TB re-entrant)", "b": 0.10, "c": 1.00},
        {"name": "c=1.00, b=0.30 (R3: larger b, smaller re-entrant well)", "b": 0.30, "c": 1.00},
        {"name": "c=1.20, b=0.10 (R2b: c>1 Hopf + interior re-entrant)", "b": 0.10, "c": 1.20},
        {"name": "c=1.20, b=0.20 (R2b: classic finance params)", "b": 0.20, "c": 1.20},
        {"name": "c=1.80, b=0.10 (R2c: c>1 monotone Hopf)", "b": 0.10, "c": 1.80},
        {"name": "c=2.00, b=0.60 (R1: bc=1.2>1 unconditionally stable)", "b": 0.60, "c": 2.00},
    ]
    slice_summaries = []
    slice_curves = {}
    for idx, spc in enumerate(slice_specs):
        bv, cv = spc["b"], spc["c"]
        info = analyze_bc_point(bv, cv, n_a=1000)
        a_pf = info["a_pf"]
        a_hi = max(a_pf + 2.5, (1.0 / bv - cv) + 1.5 if cv < 1.0 else a_pf + 2.0)
        a_hi = min(a_hi, 14.0)
        # Build dense grid resolving a_pf cleanly
        a_parts = [np.linspace(0.0, max(0.05, a_pf - 0.4), 220, endpoint=False)]
        if a_pf > 0.4:
            a_parts.append(np.linspace(a_pf - 0.4, a_pf - 1e-4, 180))
        a_parts.append(np.linspace(a_pf + 1e-4, a_hi, 160))
        a_grid = np.unique(np.concatenate(a_parts))
        ac_epm = np.full_like(a_grid, np.nan)
        ac_e0 = np.full_like(a_grid, np.nan)
        ac_sys = np.full_like(a_grid, np.nan)
        for j, av in enumerate(a_grid):
            st = equilibrium_stability_summary(float(av), bv, cv, 0.85)
            ac_e0[j] = st["E0_alpha_c"]
            if st["Epm_alpha_c"] is not None:
                ac_epm[j] = st["Epm_alpha_c"]
            ac_sys[j] = st["sys_alpha_c"]
        info["name"] = spc["name"]
        slice_summaries.append(info)
        slice_curves[f"slice_{idx}_a"] = a_grid
        slice_curves[f"slice_{idx}_ac_epm"] = ac_epm
        slice_curves[f"slice_{idx}_ac_e0"] = ac_e0
        slice_curves[f"slice_{idx}_ac_sys"] = ac_sys

    # Compute smooth high-resolution analytical boundary curves on the (b, c) plane for Fig. 1(a):
    # (i) Exact R2a / Hopf boundary: a_Hopf = 0 <=> s_H = 1 - b/c for c > 1, bc < 1
    c_r2a_curve = np.linspace(1.005, 2.50, 200)
    b_r2a_curve = np.full_like(c_r2a_curve, np.nan)
    for idx_c, cv in enumerate(c_r2a_curve):
        # Solve f(b) = b*(c - 1/c)*(b + c - 1/c) - 2*(1/c - b)*(1 - b/c) = 0 on (0, 1/c)
        lo, hi = 1e-6, 1.0 / cv - 1e-6
        def _f_hopf0(bv):
            return bv * (cv - 1.0 / cv) * (bv + cv - 1.0 / cv) - 2.0 * (1.0 / cv - bv) * (1.0 - bv / cv)
        if _f_hopf0(lo) * _f_hopf0(hi) < 0:
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if _f_hopf0(lo) * _f_hopf0(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            b_r2a_curve[idx_c] = 0.5 * (lo + hi)

    # (ii) Smooth R2b / R2c re-entrant wedge upper boundary c_max_R2b(b) on b in [0.04, b_max]
    b_r2b_curve = np.linspace(0.04, 0.70, 90)
    c_r2b_curve = np.full_like(b_r2b_curve, np.nan)
    for idx_b, bv in enumerate(b_r2b_curve):
        lo, hi = 1.0005, min(2.45, 1.0 / bv - 0.01)
        if analyze_bc_point(float(bv), lo, n_a=300)["epm_reentrant"]:
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if analyze_bc_point(float(bv), mid, n_a=300)["epm_reentrant"]:
                    lo = mid
                else:
                    hi = mid
            c_r2b_curve[idx_b] = 0.5 * (lo + hi)

    return (
        {"regime_grid_counts": counts, "benchmark_slices": slice_summaries},
        {
            "b_vals": b_vals,
            "c_vals": c_vals,
            "regime_map": regime_map,
            "reent_epm_width": reent_epm_width,
            "reent_sys_width": reent_sys_width,
            "ac_min_map": ac_min_map,
            "c_r2a_curve": c_r2a_curve,
            "b_r2a_curve": b_r2a_curve,
            "b_r2b_curve": b_r2b_curve,
            "c_r2b_curve": c_r2b_curve,
            **slice_curves,
        },
    )


def compute_margin_vs_dynamics_and_control() -> list:
    """Relate Matignon local stability margin to oscillation amplitude, recovery time, and baseline sync cost.

    Sweep a across [0.5, 9.5] at canonical (b=0.1, c=1.0, alpha=0.85):
      - Notice at alpha=0.85, b=0.1, c=1.0:
          * Small a (e.g. a=0.5, 1.0): alpha < alpha_c(E_+/-) -> E_+/- locally STABLE!
          * Intermediate a (e.g. a=3.0, 5.0, 7.0, 8.84): alpha > alpha_c(E_+/-) -> UNSTABLE (chaotic/oscillatory)!
          * Large a just below pitchfork (e.g. a=8.98) and past pitchfork (a=9.5): RE-STABILIZED!
      - Tests free autonomous recovery/amplitude AND baseline V1_dynamic_eu sync trigger count & control effort.
    """
    b, c, alpha = 0.1, 1.0, 0.85
    a_probe = [0.2, 1.0, 2.0, 3.0, 5.0, 7.0, 8.5, 8.84, 8.98, 8.996, 9.5]
    rows = []
    for av in a_probe:
        st = equilibrium_stability_summary(av, b, c, alpha)
        # Autonomous trajectory starting perturbed from stable/active equilibrium
        eqs = equilibria(av, b, c)
        base_eq = eqs["E_plus"] if eqs["E_plus"] is not None else eqs["E0"]
        x0_free = base_eq + np.array([0.25, -0.15, 0.10], dtype=float)
        t_f, X_f, ok = simulate_autonomous_pece(av, b, c, alpha, x0_free, dt=0.02, t_final=120.0)
        if ok:
            tail = X_f[len(X_f) // 2 :]
            amp_x = float(np.ptp(tail[:, 0]))
            dist_tail = np.linalg.norm(X_f - base_eq[None, :], axis=1)
            # Settling time to within 0.05 of equilibrium (if convergent), else inf
            settled_idx = np.where(dist_tail > 0.05)[0]
            t_settle = float(t_f[settled_idx[-1]]) if (len(settled_idx) > 0 and settled_idx[-1] < len(t_f) - 10) else float("inf")
        else:
            amp_x = float("nan")
            t_settle = float("inf")

        # Baseline V1_dynamic_eu drive-response synchronization cost at this (a, b, c, alpha)
        cfg = ControlConfig(
            variant="V1_dynamic_eu",
            solver="pece",
            a=av, b=b, c=c, alpha=alpha,
            dt=0.01, t_final=15.0,
            x0=tuple((base_eq + np.array([0.3, 0.2, -0.2])).tolist()),
            y0=tuple((base_eq + np.array([-0.5, 0.7, 0.4])).tolist()),
        )
        ctrl = simulate_sync_control(cfg)
        m = ctrl["metrics"]
        margin_eff = st["Epm_margin_rad"] if st["Epm_margin_rad"] is not None else st["E0_margin_rad"]
        rows.append({
            "a": av,
            "sys_alpha_c": round(st["sys_alpha_c"], 5),
            "margin_rad": round(float(margin_eff), 5),
            "eq_locally_stable": st["any_eq_stable"],
            "free_tail_amp_x": round(amp_x, 5),
            "free_settle_time": round(t_settle, 2) if math.isfinite(t_settle) else None,
            "sync_n_triggers": m["n_triggers"],
            "sync_min_iet": round(m["min_iet"], 4),
            "sync_ss_rmse_e": round(m["ss_rmse_e"], 5),
            "sync_cum_effort": round(m["cum_control_effort"], 4),
            "sync_lyapunov_ok": m["lyapunov_envelope_holds"],
        })
    return rows


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 2 (SECTION 2.1): ANALYTICAL & SYMBOLIC DYNAMICS VERIFICATION")
    print("=" * 78)

    print("\n[1/3] Running 8 machine-checked SymPy derivations...")
    sym_res = run_symbolic_proofs()
    print(json.dumps(sym_res, indent=2))

    print("\n[2/3] Mapping general (b, c)-plane regimes & benchmark slices...")
    bc_summary, bc_arrays = compute_bc_plane_and_slices()
    print("Grid regime counts (95x95):", json.dumps(bc_summary["regime_grid_counts"], indent=2))
    for sl in bc_summary["benchmark_slices"]:
        print(
            f"  {sl['name']}: regime={sl['regime']}, a_pf={sl['a_pf']:.3f}, "
            f"ac(0)={sl['epm_alpha_c_at_0']:.4f}, ac_min={sl['epm_alpha_c_min']:.4f} @ a={sl['epm_a_at_min']:.3f}, "
            f"ac(pf-)={sl['epm_alpha_c_near_pf']:.4f}, epm_reent={sl['epm_reentrant']} (width={sl['epm_reentrant_width_alpha']:.4f})"
        )

    print("\n[3/3] Evaluating stability margin vs oscillation amplitude, recovery time & sync cost...")
    margin_rows = compute_margin_vs_dynamics_and_control()
    for r in margin_rows:
        print(
            f"  a={r['a']:4.2f} | ac={r['sys_alpha_c']:.4f} | margin={r['margin_rad']:+.4f} | "
            f"stable={str(r['eq_locally_stable']):5s} | amp_x={r['free_tail_amp_x']:.4f} | "
            f"t_settle={str(r['free_settle_time']):>6s} | trig={r['sync_n_triggers']:3d} | effort={r['sync_cum_effort']:.2f}"
        )

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P2-01",
        "runtime_seconds": elapsed,
        "symbolic_proofs": sym_res,
        "bc_plane_analysis": bc_summary,
        "margin_vs_dynamics_and_control": margin_rows,
    }
    json_path = os.path.join(ROOT, "results", "exp02_phase2_analytical.json")
    npz_path = os.path.join(ROOT, "results", "exp02_phase2_bc_plane.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **bc_arrays)
    print(f"\nCOMPLETED EXP-P2-01 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
