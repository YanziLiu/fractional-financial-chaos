"""Analytical & numerical dynamics engine for the 3D Caputo fractional financial system.

System (Ma & Chen 2001; Chen 2008):
    _0^C D_t^alpha x = z + (y - a) x
    _0^C D_t^alpha y = 1 - b y - x^2
    _0^C D_t^alpha z = -x - c z
with a >= 0, b > 0, c > 0, alpha in (0, 1].

Provides:
  1. Exact equilibria E_0, E_+/- and Jacobian matrices.
  2. Exact Matignon critical fractional orders alpha_c(E_0), alpha_c(E_+/-),
     and exact rational root-locus parameterization Phi(r; b, c) = cos^2(pi*alpha_c/2).
  3. Exact (b, c)-plane classification of re-entrant stability regimes.
  4. High-accuracy fractional PECE / full-history GL / short-memory GL integrators.
  5. Fractional Benettin-QR variational Lyapunov exponent spectrum (Danca & Kuznetsov 2018)
     + twin-trajectory divergence cross-check.
  6. Gottwald-Melbourne 0-1 test for chaos (with explicit sampling-interval handling).
  7. Poincare section crossing extractor and attractor/regime classifier.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.special import gamma

from src.fractional_solvers import (
    pece_weights,
    gl_binomial_weights,
)


def financial_nominal_rhs(state: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exact 3D financial chaotic system RHS (Ma & Chen 2001; Chen 2008)."""
    x, y, z = state
    return np.array([z + (y - a) * x, 1.0 - b * y - x * x, -x - c * z], dtype=float)


# ==============================================================================
# 1. Exact Equilibria, Jacobians, and Matignon Critical Orders
# ==============================================================================

def pitchfork_threshold(b: float, c: float) -> float:
    """Exact pitchfork threshold a_pf = 1/b - 1/c where E_+/- bifurcate from E_0."""
    return 1.0 / b - 1.0 / c


def equilibria(a: float, b: float, c: float) -> Dict[str, Optional[np.ndarray]]:
    """Return exact equilibria E0 and (if a < a_pf) E_plus, E_minus."""
    e0 = np.array([0.0, 1.0 / b, 0.0], dtype=float)
    s = 1.0 - a * b - b / c  # x*^2 = b * (a_pf - a)
    if s > 1e-14:
        x_star = math.sqrt(s)
        y_star = a + 1.0 / c
        z_star = -x_star / c
        ep = np.array([x_star, y_star, z_star], dtype=float)
        em = np.array([-x_star, y_star, -z_star], dtype=float)
    else:
        ep, em = None, None
    return {"E0": e0, "E_plus": ep, "E_minus": em, "s_x2": float(s), "a_pf": pitchfork_threshold(b, c)}


def financial_jacobian(state: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Exact Jacobian J(x, y, z) of the nominal financial system."""
    x, y, _ = state
    return np.array(
        [
            [y - a, x, 1.0],
            [-2.0 * x, -b, 0.0],
            [-1.0, 0.0, -c],
        ],
        dtype=float,
    )


def matignon_critical_order(eigvals: np.ndarray) -> float:
    """Matignon stability threshold alpha_c = (2/pi) * min_j |arg(lambda_j)| clipped to [0, 1].

    Equilibrium is locally asymptotically stable iff alpha < alpha_c (for alpha in (0, 1]).
    Note: if all Re(lambda_j) < 0, min |arg| > pi/2 so alpha_c = 1.0 (stable for all alpha <= 1).
    If any real lambda_j > 0, min |arg| = 0 so alpha_c = 0.0 (unstable for all alpha > 0).
    """
    angles = np.abs(np.angle(eigvals))
    min_ang = float(np.min(angles))
    return float(min(1.0, max(0.0, (2.0 / math.pi) * min_ang)))


def equilibrium_stability_summary(a: float, b: float, c: float, alpha: float) -> dict:
    """Complete linear & Matignon stability analysis of E0 and E_+/- at (a, b, c, alpha)."""
    eqs = equilibria(a, b, c)
    J0 = financial_jacobian(eqs["E0"], a, b, c)
    ev0 = np.linalg.eigvals(J0)
    ac0 = matignon_critical_order(ev0)
    margin0 = float(np.min(np.abs(np.angle(ev0))) - 0.5 * math.pi * alpha)

    out = {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "a_pf": float(eqs["a_pf"]),
        "E0_alpha_c": ac0,
        "E0_stable": bool(margin0 > 1e-12),
        "E0_margin_rad": margin0,
        "E0_eigvals": [(float(np.real(v)), float(np.imag(v))) for v in ev0],
        "Epm_exists": eqs["E_plus"] is not None,
        "Epm_alpha_c": None,
        "Epm_stable": False,
        "Epm_margin_rad": None,
        "Epm_eigvals": None,
    }
    if eqs["E_plus"] is not None:
        Jp = financial_jacobian(eqs["E_plus"], a, b, c)
        evp = np.linalg.eigvals(Jp)
        acp = matignon_critical_order(evp)
        marginp = float(np.min(np.abs(np.angle(evp))) - 0.5 * math.pi * alpha)
        out["Epm_alpha_c"] = acp
        out["Epm_stable"] = bool(marginp > 1e-12)
        out["Epm_margin_rad"] = marginp
        out["Epm_eigvals"] = [(float(np.real(v)), float(np.imag(v))) for v in evp]
        out["any_eq_stable"] = bool(out["E0_stable"] or out["Epm_stable"])
        out["sys_alpha_c"] = max(ac0, acp)
    else:
        out["any_eq_stable"] = bool(out["E0_stable"])
        out["sys_alpha_c"] = ac0
    return out


# ==============================================================================
# 2. Exact Root-Locus Re-Entrant Stability Analysis in the (b, c) Plane
# ==============================================================================

def epm_root_locus_phi(r: np.ndarray, b: float, c: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact rational root-locus parameterization for E_+/-:
        s(r)   = r * (r - b) * (r - (c - 1/c)) / (2 * (c - r))
        Phi(r) = cos^2(pi * alpha_c / 2) = (r - p2)^2 * (c - r) / (4 * c * (r - b) * (r - (c - 1/c)))
    where -r is the negative real eigenvalue of J(E_+/-) and p2 = b + c - 1/c.
    Valid on r in (max(b, c - 1/c, p2), c) whenever complex unstable pair exists (u = (r - p2)/2 > 0, v^2 > 0).
    """
    p2 = b + c - 1.0 / c
    d_c = c - 1.0 / c
    s_val = r * (r - b) * (r - d_c) / (2.0 * (c - r))
    phi_val = ((r - p2) ** 2) * (c - r) / (4.0 * c * (r - b) * (r - d_c))
    return s_val, phi_val


def analyze_bc_point(b: float, c: float, n_a: int = 800) -> dict:
    """Classify the exact stability & re-entrant structure of (b, c) across a in [0, a_max].

    Returns exact regime code, pitchfork/Hopf thresholds, minimum of alpha_c(E_+/-),
    and whether strictly non-monotonic re-entrant stability exists on a >= 0.
    """
    a_pf = 1.0 / b - 1.0 / c
    if a_pf <= 1e-12:
        # E_+/- never exist for a >= 0; only E0 exists.
        # Check E0 stability at a=0: Delta0 = c*(0 - a_pf) >= 0, tau0 = 1/b - c <= 0 if c >= 1/b.
        a_hopf0 = 1.0 / b - c
        return {
            "b": b, "c": c, "a_pf": a_pf,
            "regime": "R0_no_Epm",
            "epm_reentrant": False,
            "sys_reentrant": False,
            "epm_alpha_c_min": None,
            "epm_a_at_min": None,
            "a_hopf_epm": None,
            "a_hopf_e0": a_hopf0 if a_hopf0 > 0 else None,
        }

    # Evaluate alpha_c(E_+/-) across a in [0, a_pf) with dense clustering near a_pf
    u_grid = np.concatenate([
        np.linspace(0.0, 0.95, int(0.65 * n_a), endpoint=False),
        1.0 - np.geomspace(0.05, 1e-6, int(0.35 * n_a)),
    ])
    a_grid = u_grid * a_pf
    ac_epm = np.empty_like(a_grid)
    for i, a_val in enumerate(a_grid):
        eqs = equilibria(a_val, b, c)
        Jp = financial_jacobian(eqs["E_plus"], a_val, b, c)
        ac_epm[i] = matignon_critical_order(np.linalg.eigvals(Jp))

    idx_min = int(np.argmin(ac_epm))
    ac_min = float(ac_epm[idx_min])
    a_at_min = float(a_grid[idx_min])
    ac_at_0 = float(ac_epm[0])
    ac_near_pf = float(ac_epm[-1])

    # Analytical Hopf thresholds
    p2 = b + c - 1.0 / c
    d_c = c - 1.0 / c
    bc_prod = b * c

    a_hopf_epm = None
    if c > 1.0 and bc_prod < 1.0:
        s_hopf = b * d_c * p2 / (2.0 * (1.0 / c - b))
        a_hopf_epm = a_pf - s_hopf / b

    a_hopf_e0 = (1.0 / b - c) if c < 1.0 else None

    # Detect strict interior minimum of alpha_c(E_+/-) on (0, a_pf):
    # i.e., alpha_c drops below BOTH alpha_c(0) AND alpha_c(a_pf^-) by > 1e-4
    epm_has_interior_min = bool(
        (ac_min < 1.0 - 1e-4)
        and (ac_at_0 - ac_min > 1e-4)
        and (ac_near_pf - ac_min > 1e-4)
    )
    # Composite system re-entrant stability (E_+/- at small a, unstable well, E_+/- or E_0 re-stabilization at large a):
    # Note: for a > max(a_pf, a_hopf_e0), E_0 is ALWAYS stable (alpha_c(E0) = 1.0)!
    # Thus composite re-entrance exists whenever alpha_c(0) > min_a sys_alpha_c(a) (so increasing a destabilizes then re-stabilizes)!
    sys_reentrant = bool((ac_min < 1.0 - 1e-4) and (ac_at_0 - ac_min > 1e-4))

    if bc_prod >= 1.0 and c > 1.0:
        regime = "R1_uncond_stable"
    elif c > 1.0 and bc_prod < 1.0:
        if a_hopf_epm is not None and a_hopf_epm <= 0.0:
            regime = "R2a_stable_on_a_ge_0"
        elif epm_has_interior_min:
            regime = "R2b_hopf_reentrant_Epm"
        else:
            regime = "R2c_hopf_monotone_Epm"
    elif abs(c - 1.0) <= 1e-9:
        regime = "R3_TB_pure_frac_reentrant" if epm_has_interior_min else "R3_TB_monotone"
    else:
        # b < c < 1: E_+/- hits alpha_c -> 0 at a_pf, and E0 remains unstable on (a_pf, 1/b - c)
        regime = "R4_subunity_c_pitchfork_well"

    return {
        "b": float(b),
        "c": float(c),
        "a_pf": float(a_pf),
        "bc": float(bc_prod),
        "p2": float(p2),
        "regime": regime,
        "epm_reentrant": epm_has_interior_min,
        "sys_reentrant": sys_reentrant,
        "epm_alpha_c_at_0": ac_at_0,
        "epm_alpha_c_min": ac_min,
        "epm_alpha_c_near_pf": ac_near_pf,
        "epm_a_at_min": a_at_min,
        "epm_reentrant_width_alpha": float(max(0.0, min(ac_at_0, ac_near_pf) - ac_min)) if epm_has_interior_min else 0.0,
        "sys_reentrant_width_alpha": float(max(0.0, ac_at_0 - ac_min)) if sys_reentrant else 0.0,
        "a_hopf_epm": float(a_hopf_epm) if a_hopf_epm is not None else None,
        "a_hopf_e0": float(a_hopf_e0) if a_hopf_e0 is not None else None,
    }


# ==============================================================================
# 3. Fast Fractional Integrators (PECE, Full-History GL, Short-Memory GL)
# ==============================================================================

def simulate_autonomous_pece(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x0: np.ndarray,
    dt: float,
    t_final: float,
    blowup_radius: float = 1e4,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Diethelm-Ford-Freed PECE integration of the autonomous financial system.

    For alpha == 1.0, uses classic RK4 for exact integer-order reference.
    Returns (t, X, bounded_ok).
    """
    N = int(round(t_final / dt))
    t = np.arange(N + 1, dtype=float) * dt
    X = np.zeros((N + 1, 3), dtype=float)
    X[0] = np.asarray(x0, dtype=float)

    if abs(alpha - 1.0) < 1e-12:
        for n in range(N):
            xn = X[n]
            k1 = financial_nominal_rhs(xn, a, b, c)
            k2 = financial_nominal_rhs(xn + 0.5 * dt * k1, a, b, c)
            k3 = financial_nominal_rhs(xn + 0.5 * dt * k2, a, b, c)
            k4 = financial_nominal_rhs(xn + dt * k3, a, b, c)
            xn1 = xn + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(xn1)) or np.linalg.norm(xn1) > blowup_radius:
                return t[: n + 1], X[: n + 1], False
            X[n + 1] = xn1
        return t, X, True

    b_w, a_mid, c_scale = pece_weights(alpha, dt, N)
    F = np.zeros((N + 1, 3), dtype=float)
    x0_arr = X[0].copy()

    for n in range(N):
        xn = X[n]
        fx = np.array(
            [
                xn[2] + (xn[1] - a) * xn[0],
                1.0 - b * xn[1] - xn[0] * xn[0],
                -xn[0] - c * xn[2],
            ],
            dtype=float,
        )
        F[n] = fx
        # Predictor
        x_pred = x0_arr + b_w[n::-1] @ F[: n + 1]
        fx_pred = np.array(
            [
                x_pred[2] + (x_pred[1] - a) * x_pred[0],
                1.0 - b * x_pred[1] - x_pred[0] * x_pred[0],
                -x_pred[0] - c * x_pred[2],
            ],
            dtype=float,
        )
        a0 = c_scale * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
        hist = a0 * F[0]
        if n >= 1:
            hist = hist + (a_mid[n - 1 :: -1] @ F[1 : n + 1])
        xn1 = x0_arr + hist + c_scale * fx_pred
        if not np.all(np.isfinite(xn1)) or float(np.dot(xn1, xn1)) > blowup_radius * blowup_radius:
            return t[: n + 1], X[: n + 1], False
        X[n + 1] = xn1
    return t, X, True


def simulate_autonomous_gl(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x0: np.ndarray,
    dt: float,
    t_final: float,
    memory_steps: Optional[int] = None,
    blowup_radius: float = 1e4,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Explicit Grunwald-Letnikov integration (full memory if memory_steps is None,
    or finite short-memory truncation L = memory_steps following Podlubny 1999 & Coccolo 2026).

    Uses shifted Caputo form D_t^alpha (X - x0) = f(X), exact for constant initial history.
    """
    N = int(round(t_final / dt))
    t = np.arange(N + 1, dtype=float) * dt
    X = np.zeros((N + 1, 3), dtype=float)
    DX = np.zeros((N + 1, 3), dtype=float)
    x0_arr = np.asarray(x0, dtype=float)
    X[0] = x0_arr

    w_len = (N + 1) if memory_steps is None else min(N + 1, memory_steps + 1)
    w_gl = gl_binomial_weights(alpha, w_len)
    w_tail = w_gl[1:]  # length w_len - 1
    h_alpha = dt ** alpha

    for n in range(N):
        xn = X[n]
        fx = np.array(
            [
                xn[2] + (xn[1] - a) * xn[0],
                1.0 - b * xn[1] - xn[0] * xn[0],
                -xn[0] - c * xn[2],
            ],
            dtype=float,
        )
        m_eff = n + 1 if memory_steps is None else min(n + 1, memory_steps)
        # Sum_{j=1}^{m_eff} w_j * DX[n + 1 - j]
        # DX[n + 1 - m_eff : n + 1][::-1] has entries DX[n], DX[n-1], ..., DX[n + 1 - m_eff]
        mem = w_tail[:m_eff] @ DX[n + 1 - m_eff : n + 1][::-1]
        dx_next = h_alpha * fx - mem
        xn1 = x0_arr + dx_next
        if not np.all(np.isfinite(xn1)) or float(np.dot(xn1, xn1)) > blowup_radius * blowup_radius:
            return t[: n + 1], X[: n + 1], False
        DX[n + 1] = dx_next
        X[n + 1] = xn1
    return t, X, True


# ==============================================================================
# 4. Fractional Benettin-QR Lyapunov Exponent Spectrum (Danca & Kuznetsov 2018)
# ==============================================================================

def fractional_lyapunov_spectrum_pece(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x0: np.ndarray,
    dt: float = 0.02,
    t_transient: float = 60.0,
    t_eval: float = 200.0,
    qr_interval_steps: int = 25,
    X_precomputed: Optional[np.ndarray] = None,
) -> dict:
    """Compute the 3-exponent fractional Lyapunov spectrum via EXACT full-memory PECE variational QR.

    Mathematical basis (Danca & Kuznetsov, IJBC 2018; linearity of Caputo Volterra integral):
      - Integrates the base trajectory x(t) on [0, t_transient + t_eval] via PECE (or uses X_precomputed).
      - Integrates the 3x3 fundamental variational matrix Phi(tau) on [0, t_eval] solving
          _0^C D_tau^alpha Phi(tau) = J(x(t_transient + tau)) Phi(tau),  Phi(0) = I_3
        with FULL fractional memory (ZERO memory resets!).
      - At each QR orthonormalization step n_k, computes Phi(n_k) = Q_k R_k (diag(R_k) > 0),
        accumulates log(diag(R_k)), and RIGHT-MULTIPLIES the entire stored initial state Phi_0
        and RHS history F_hist[0..n_k-1] by R_k^{-1}. By right-linearity of _0^C D_tau^alpha,
        this preserves the exact global Caputo fundamental solution while keeping condition
        number = 1 at every QR step and eliminating the short-time Mittag-Leffler transient-growth
        artifact caused by naive block-reset QR!
      - For alpha == 1.0, uses classic RK4 variational QR.
    """
    n_tr = int(round(t_transient / dt))
    n_ev = int(round(t_eval / dt))
    n_tot = n_tr + n_ev

    if X_precomputed is not None:
        X = X_precomputed
        ok = len(X) >= n_tot + 1
    else:
        _, X, ok = simulate_autonomous_pece(a, b, c, alpha, x0, dt, t_transient + t_eval)
    if not ok or len(X) < n_tot + 1:
        return {
            "bounded": False,
            "lyapunov_exponents": [float("nan")] * 3,
            "lle": float("nan"),
            "le_sum": float("nan"),
            "kaplan_yorke_dim": float("nan"),
            "t_eval": 0.0,
            "le_convergence_tail": [],
        }

    X_ev = X[n_tr : n_tot + 1]
    K = int(qr_interval_steps)
    n_blocks = n_ev // K
    log_sum = np.zeros(3, dtype=float)
    le_history = []

    if abs(alpha - 1.0) < 1e-12:
        Q = np.eye(3, dtype=float)
        for blk in range(n_blocks):
            idx0 = blk * K
            V = Q.copy()
            for m in range(K):
                x_m = X_ev[idx0 + m]
                x_m1 = X_ev[idx0 + m + 1]
                x_mid = 0.5 * (x_m + x_m1)
                J1 = financial_jacobian(x_m, a, b, c)
                J2 = financial_jacobian(x_mid, a, b, c)
                J4 = financial_jacobian(x_m1, a, b, c)
                k1 = J1 @ V
                k2 = J2 @ (V + 0.5 * dt * k1)
                k3 = J2 @ (V + 0.5 * dt * k2)
                k4 = J4 @ (V + dt * k3)
                V = V + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            Q_new, R_new = np.linalg.qr(V)
            diag_R = np.diag(R_new)
            signs = np.where(diag_R >= 0.0, 1.0, -1.0)
            Q = Q_new * signs[None, :]
            log_sum += np.log(np.maximum(np.abs(diag_R), 1e-300))
            elapsed = (blk + 1) * K * dt
            if (blk + 1) % max(1, n_blocks // 10) == 0 or blk == n_blocks - 1:
                le_history.append([round(float(elapsed), 3)] + [round(float(v), 5) for v in (log_sum / elapsed)])
    else:
        b_w, a_mid, c_scale = pece_weights(alpha, dt, n_ev)
        Phi0 = np.eye(3, dtype=float)
        Phi_cur = np.eye(3, dtype=float)
        F_hist = np.zeros((n_ev + 1, 9), dtype=float)
        blk = 0

        for n in range(n_ev):
            Jn = financial_jacobian(X_ev[n], a, b, c)
            F_hist[n] = (Jn @ Phi_cur).reshape(9)
            Phi0_flat = Phi0.reshape(9)
            phi_pred = (Phi0_flat + b_w[n::-1] @ F_hist[: n + 1]).reshape(3, 3)
            Jn1 = financial_jacobian(X_ev[n + 1], a, b, c)
            f_pred = (Jn1 @ phi_pred).reshape(9)
            a0 = c_scale * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
            hist = a0 * F_hist[0]
            if n >= 1:
                hist = hist + (a_mid[n - 1 :: -1] @ F_hist[1 : n + 1])
            Phi_cur = (Phi0_flat + hist + c_scale * f_pred).reshape(3, 3)

            if (n + 1) % K == 0:
                blk += 1
                Q_new, R_new = np.linalg.qr(Phi_cur)
                diag_R = np.diag(R_new)
                signs = np.where(diag_R >= 0.0, 1.0, -1.0)
                Q_new = Q_new * signs[None, :]
                R_new = R_new * signs[:, None]
                r_abs = np.maximum(np.abs(diag_R), 1e-300)
                log_sum += np.log(r_abs)
                try:
                    R_inv = np.linalg.inv(R_new)
                except np.linalg.LinAlgError:
                    R_inv = np.linalg.pinv(R_new)
                Phi0 = Phi0 @ R_inv
                F_hist[: n + 1] = (F_hist[: n + 1].reshape(-1, 3, 3) @ R_inv).reshape(-1, 9)
                Phi_cur = Q_new
                elapsed = blk * K * dt
                if blk % max(1, n_blocks // 10) == 0 or blk == n_blocks:
                    le_history.append([round(float(elapsed), 3)] + [round(float(v), 5) for v in (log_sum / elapsed)])

    total_time = n_blocks * K * dt
    les = log_sum / total_time
    les_sorted = np.sort(les)[::-1]

    # Kaplan-Yorke dimension D_KY (note: for 0 < alpha < 1, contracting modes decay algebraically
    # as O(t^-alpha), so finite-time negative exponents scale as -alpha*ln(T)/T -> 0^- as T->inf;
    # we report both raw finite-time D_KY and note this fractional ergodic caveat explicitly.)
    d_ky = 0.0
    csum = 0.0
    for j in range(3):
        if csum + les_sorted[j] >= 0.0:
            csum += les_sorted[j]
            d_ky = float(j + 1)
        else:
            if abs(les_sorted[j]) > 1e-12:
                d_ky = float(j) + csum / abs(les_sorted[j])
            break

    return {
        "bounded": True,
        "lyapunov_exponents": [round(float(v), 5) for v in les_sorted],
        "lle": round(float(les_sorted[0]), 5),
        "le_sum": round(float(np.sum(les_sorted)), 5),
        "kaplan_yorke_dim": round(float(d_ky), 4),
        "t_eval": round(float(total_time), 3),
        "le_convergence_tail": le_history[-3:] if le_history else [],
    }


def twin_trajectory_lle_check(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x0: np.ndarray,
    dt: float = 0.02,
    t_transient: float = 60.0,
    t_window: float = 40.0,
    eps0: float = 1e-6,
    solver: str = "pece",
) -> dict:
    """Independent finite-time divergence cross-check (twin trajectories with eps0 perturbation).

    Computes the early-growth exponential slope of log(||x_2(t) - x_1(t)|| / eps0) on
    an attractor point extracted after t_transient. Works identically with PECE or GL!
    """
    sim_fn = simulate_autonomous_pece if solver == "pece" else simulate_autonomous_gl
    _, X_tr, ok = sim_fn(a, b, c, alpha, x0, dt, t_transient)
    if not ok:
        return {"bounded": False, "twin_lle_est": float("nan"), "final_sep": float("nan")}

    x_start = X_tr[-1].copy()
    x_pert = x_start + np.array([eps0, 0.0, 0.0], dtype=float)
    t1, X1, ok1 = sim_fn(a, b, c, alpha, x_start, dt, t_window)
    _, X2, ok2 = sim_fn(a, b, c, alpha, x_pert, dt, t_window)
    if not (ok1 and ok2):
        return {"bounded": False, "twin_lle_est": float("nan"), "final_sep": float("nan")}

    sep = np.linalg.norm(X2 - X1, axis=1)
    sep = np.maximum(sep, 1e-16)
    # Fit slope before saturation (while sep < 0.1 * attractor_span and t >= 1.0)
    span = max(float(np.ptp(X1[:, 0])), 1e-3)
    sat_idx = np.where(sep > 0.15 * span)[0]
    end_idx = int(sat_idx[0]) if len(sat_idx) > 0 else len(t1) - 1
    start_idx = max(1, int(round(1.0 / dt)))
    if end_idx <= start_idx + 10:
        # Either saturated very fast or did not grow
        end_idx = min(len(t1) - 1, max(start_idx + 20, end_idx))
    log_sep = np.log(sep[start_idx : end_idx + 1])
    t_seg = t1[start_idx : end_idx + 1]
    slope = float(np.polyfit(t_seg, log_sep, 1)[0])
    return {
        "bounded": True,
        "twin_lle_est": round(slope, 5),
        "initial_sep": float(eps0),
        "final_sep": round(float(sep[-1]), 6),
        "fit_t_end": round(float(t1[end_idx]), 3),
    }


# ==============================================================================
# 5. Gottwald-Melbourne 0-1 Test for Chaos (2009) & Poincare Sections
# ==============================================================================

def gottwald_melbourne_01_test(
    series: np.ndarray,
    subsample: int = 1,
    n_c: int = 40,
    seed: int = 20260402,
) -> float:
    """Gottwald & Melbourne (2009, SIAM J. Appl. Dyn. Syst.) modified 0-1 test K_c in [0, 1].

    IMPORTANT: For continuous flows, oversampling biases K_c -> 0 (Gottwald & Melbourne 2009, Sec. 4).
    Always pass an appropriate subsample stride (e.g., ~10-20 points per oscillation period, or
    Poincare-sampled series) and verify sensitivity across strides!
    """
    phi = np.asarray(series[::subsample], dtype=float)
    phi = phi - np.mean(phi)
    std = float(np.std(phi))
    if std < 1e-7 or len(phi) < 80:
        return 0.0
    phi = phi / std

    N = len(phi)
    n_cut = max(10, min(N // 10, 100))
    rng = np.random.default_rng(seed)
    c_vals = rng.uniform(math.pi / 5.0, 4.0 * math.pi / 5.0, size=n_c)

    j_idx = np.arange(1, N + 1, dtype=float)
    n_lags = np.arange(1, n_cut + 1, dtype=float)
    mean_phi_sq = float(np.mean(phi)) ** 2
    k_list = []

    for c_val in c_vals:
        cos_jc = np.cos(j_idx * c_val)
        sin_jc = np.sin(j_idx * c_val)
        p = np.cumsum(phi * cos_jc)
        q = np.cumsum(phi * sin_jc)
        M_c = np.empty(n_cut, dtype=float)
        for idx_n, lag in enumerate(range(1, n_cut + 1)):
            dp = p[lag:] - p[:-lag]
            dq = q[lag:] - q[:-lag]
            M_c[idx_n] = float(np.mean(dp * dp + dq * dq))
        V_osc = mean_phi_sq * (1.0 - np.cos(n_lags * c_val)) / (1.0 - math.cos(c_val))
        D_c = M_c - V_osc
        # Pearson correlation between n_lags and D_c
        dn = n_lags - np.mean(n_lags)
        dd = D_c - np.mean(D_c)
        denom = math.sqrt(float(np.dot(dn, dn) * np.dot(dd, dd)))
        k_c = float(np.dot(dn, dd) / denom) if denom > 1e-15 else 0.0
        k_list.append(k_c)

    return float(np.median(k_list))


def extract_poincare_crossings(
    X: np.ndarray,
    plane_axis: int = 1,
    plane_val: Optional[float] = None,
    direction: int = 1,
) -> np.ndarray:
    """Linearly interpolated Poincare section crossings X[:, plane_axis] == plane_val."""
    coord = X[:, plane_axis]
    if plane_val is None:
        plane_val = float(np.mean(coord))
    diff = coord - plane_val
    if direction >= 0:
        idx = np.where((diff[:-1] <= 0.0) & (diff[1:] > 0.0))[0]
    else:
        idx = np.where((diff[:-1] >= 0.0) & (diff[1:] < 0.0))[0]
    if len(idx) == 0:
        return np.empty((0, 3), dtype=float)
    denom = diff[idx + 1] - diff[idx]
    denom = np.where(np.abs(denom) < 1e-15, 1e-15, denom)
    frac = -diff[idx] / denom
    pts = X[idx] + frac[:, None] * (X[idx + 1] - X[idx])
    return pts


def extract_local_maxima(series: np.ndarray, min_prominence: float = 1e-5) -> np.ndarray:
    """Extract interior local maxima of a 1D trajectory for bifurcation diagrams."""
    if len(series) < 5:
        return np.array([], dtype=float)
    s = np.asarray(series, dtype=float)
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    if len(idx) == 0:
        return np.array([], dtype=float)
    vals = s[idx]
    if np.ptp(s) < min_prominence:
        return np.array([float(np.mean(s))], dtype=float)
    return vals


def classify_trajectory_regime(
    X_tail: np.ndarray,
    lle: float,
    k01: float,
    a: float,
    b: float,
    c: float,
    amp_tol: float = 1e-3,
    lle_chaos_tol: float = 0.015,
) -> dict:
    """Multi-diagnostic regime classification (NEVER relying on amplitude alone!).

    Accounts explicitly for fractional O(t^{-alpha}) algebraic convergence to equilibria:
    a trajectory with small x-span (< 0.08), strictly negative LLE (< -0.005), K_01 < 0.1,
    and decaying second-half amplitude is classified as converging to E_0 or E_+/- rather
    than falsely labeled as a periodic orbit.

    Categories:
      0 = Fixed point E0
      1 = Fixed point E+ or E-
      2 = Asymptotically periodic / quasi-periodic oscillation (S-asymptotically periodic)
      3 = Chaotic attractor (requires BOTH LLE > lle_chaos_tol AND K_01 > 0.65 AND non-trivial Poincare)
      4 = Ambiguous / weak-chaos / long-transient boundary state
     -1 = Divergent / unbounded
    """
    amp_x = float(np.ptp(X_tail[:, 0]))
    amp_y = float(np.ptp(X_tail[:, 1]))
    amp_z = float(np.ptp(X_tail[:, 2]))
    max_amp = max(amp_x, amp_y, amp_z)
    mid = len(X_tail) // 2
    amp_x_h1 = float(np.ptp(X_tail[:mid, 0])) if mid > 5 else amp_x
    amp_x_h2 = float(np.ptp(X_tail[mid:, 0])) if mid > 5 else amp_x
    decaying_to_eq = bool((amp_x < 0.08) and (lle < -0.005) and (k01 < 0.1) and (amp_x_h2 <= amp_x_h1 + 1e-4))
    mean_pt = np.mean(X_tail[mid:], axis=0) if mid > 5 else np.mean(X_tail, axis=0)

    eqs = equilibria(a, b, c)
    dist_e0 = float(np.linalg.norm(mean_pt - eqs["E0"]))
    dist_ep = float(np.linalg.norm(mean_pt - eqs["E_plus"])) if eqs["E_plus"] is not None else float("inf")
    dist_em = float(np.linalg.norm(mean_pt - eqs["E_minus"])) if eqs["E_minus"] is not None else float("inf")

    if max_amp < amp_tol or decaying_to_eq:
        if dist_e0 <= min(dist_ep, dist_em) and dist_e0 < 0.35:
            code, label = 0, "Equilibrium_E0"
        elif min(dist_ep, dist_em) < 0.35:
            code, label = 1, "Equilibrium_Epm"
        elif eqs["E_plus"] is None:
            code, label = 0, "Equilibrium_E0"
        else:
            code, label = 1, "Equilibrium_Epm"
    else:
        # Oscillatory or chaotic: require multi-diagnostic agreement for chaos!
        maxima = extract_local_maxima(X_tail[:, 0])
        n_unique_peaks = len(np.unique(np.round(maxima, 2))) if len(maxima) > 0 else 0
        if lle > lle_chaos_tol and k01 > 0.65 and n_unique_peaks >= 6:
            code, label = 3, "Chaos"
        elif lle <= lle_chaos_tol and k01 < 0.35:
            code, label = 2, "Periodic_or_QuasiPeriodic"
        else:
            code, label = 4, "Transitional_or_WeakChaos"

    return {
        "regime_code": code,
        "regime_label": label,
        "amp_x": round(amp_x, 5),
        "max_amp": round(max_amp, 5),
        "lle": round(float(lle), 5),
        "k01": round(float(k01), 4),
        "mean_x": round(float(mean_pt[0]), 5),
        "dist_E0": round(dist_e0, 5),
        "dist_Epm": round(min(dist_ep, dist_em), 5),
    }
