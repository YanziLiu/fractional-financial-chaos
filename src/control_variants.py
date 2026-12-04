"""Drive-response fractional financial chaos synchronization controllers (Phase 1).

Strictly distinguishes:
  - V0_unmodified_trigger : Baseline design kept as a counterexample
                       (Riemann-Liouville sliding surface & state-only trigger).
  - V1_static_eu     : Minimal rigorous revision with Caputo-compatible sliding surface (M1),
                       unified K = Lambda (M2), and static actuator-side mixed trigger
                       ||e_u(t)|| >= sigma_u ||s(t)|| + delta_u (M3a). Baseline adaptive law unchanged.
  - V1_dynamic_eu    : Same M1, M2, and baseline adaptive law, paired with active Girard-style
                       dynamic trigger theta*(||e_u||^2 - sigma_u^2 ||s||^2 - delta_u^2) >= eta(t) (M3b),
                       where eta(t) > 0 strictly participates in triggering.

Supports BOTH independent fractional ODE solvers ('pece' and 'gl') for solver cross-verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.special import gamma

from src.fractional_solvers import (
    eval_rl_integral_trap,
    gl_binomial_weights,
    pece_weights,
    rl_integral_trapezoidal_weights,
)


@dataclass
class ControlConfig:
    a: float = 0.9
    b: float = 0.1
    c: float = 1.0
    alpha: float = 0.95
    x0: tuple = (0.2, 1.5, -0.3)
    y0: tuple = (-1.0, 2.8, 0.9)
    dt: float = 0.005
    t_final: float = 15.0
    variant: str = "V1_static_eu"  # V0_unmodified_trigger | V1_static_eu | V1_dynamic_eu
    solver: str = "pece"  # pece | gl
    # Gains
    lam: tuple = (2.5, 2.5, 2.5)
    k_gain: tuple = (2.5, 2.5, 2.5)  # For V1, theorem sets K = Lambda
    kappa_sw: tuple = (0.35, 0.35, 0.35)  # Original epsilon_i switching gain
    eta_exp: tuple = (2.0, 2.0, 2.0)  # Exponential reaching gain H
    delta_sat: float = 0.08  # Boundary layer delta
    gamma_ad: tuple = (1.0, 1.0, 1.0)
    mu_sigma: tuple = (0.15, 0.15, 0.15)
    rho_init: tuple = (0.10, 0.10, 0.10)
    # Trigger parameters
    sigma_trig: float = 0.18  # For V0 (state trigger)
    delta_0: float = 0.025  # For V0 (state trigger)
    sigma_u: float = 0.60  # For V1 (must satisfy 0 < sigma_u < min(eta_exp))
    delta_u: float = 0.15  # For V1 deadband (> 0)
    # Dynamic auxiliary variable parameters
    beta_aux: float = 1.0
    theta_dyn: float = 0.5
    eta_init: float = 0.5


def financial_nominal_rhs(st: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return np.array(
        [
            st[2] + (st[1] - a) * st[0],
            1.0 - b * st[1] - st[0] * st[0],
            -st[0] - c * st[2],
        ],
        dtype=float,
    )


def default_uncertainty(st: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return scale * np.array(
        [
            0.08 * np.sin(st[0]),
            0.06 * np.cos(st[1]),
            0.08 * np.sin(st[2]),
        ],
        dtype=float,
    )


def default_disturbance(ti: float) -> np.ndarray:
    burst = 1.2 * np.exp(-0.5 * ((ti - 6.0) / 0.9) ** 2)
    return np.array(
        [
            0.15 * np.sin(1.7 * ti) + 0.8 * burst,
            -0.15 * np.cos(1.3 * ti) - 1.0 * burst,
            0.15 * np.sin(2.1 * ti) + 0.9 * burst,
        ],
        dtype=float,
    )


def compute_ideal_control(
    x: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    s: np.ndarray,
    rho: np.ndarray,
    cfg: ControlConfig,
) -> np.ndarray:
    """Component-wise nominal controller of the baseline design."""
    k_v = np.asarray(cfg.k_gain, dtype=float)
    kap_v = np.asarray(cfg.kappa_sw, dtype=float)
    eta_v = np.asarray(cfg.eta_exp, dtype=float)
    sat_s = np.clip(s / cfg.delta_sat, -1.0, 1.0)
    u1 = (
        -e[2]
        - (y[1] - cfg.a) * e[0]
        - x[0] * e[1]
        - k_v[0] * e[0]
        - (rho[0] + kap_v[0]) * sat_s[0]
        - eta_v[0] * s[0]
    )
    u2 = (
        cfg.b * e[1]
        + (y[0] + x[0]) * e[0]
        - k_v[1] * e[1]
        - (rho[1] + kap_v[1]) * sat_s[1]
        - eta_v[1] * s[1]
    )
    u3 = (
        e[0]
        + cfg.c * e[2]
        - k_v[2] * e[2]
        - (rho[2] + kap_v[2]) * sat_s[2]
        - eta_v[2] * s[2]
    )
    return np.array([u1, u2, u3], dtype=float)


def simulate_sync_control(
    cfg: ControlConfig,
    uncert_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    disturb_fn: Optional[Callable[[float], np.ndarray]] = None,
    rho_true_bound: Optional[np.ndarray] = None,
) -> dict:
    """Simulate drive-response fractional synchronization under exact controller variant."""
    if uncert_fn is None:
        uncert_fn = lambda st: default_uncertainty(st, 1.0)
    if disturb_fn is None:
        disturb_fn = default_disturbance

    dt = cfg.dt
    N = int(round(cfg.t_final / dt))
    t = np.arange(N + 1, dtype=float) * dt
    x0 = np.asarray(cfg.x0, dtype=float)
    y0 = np.asarray(cfg.y0, dtype=float)
    e0 = y0 - x0

    lam_v = np.asarray(cfg.lam, dtype=float)
    gam_v = np.asarray(cfg.gamma_ad, dtype=float)
    mu_v = np.asarray(cfg.mu_sigma, dtype=float)
    eta_v = np.asarray(cfg.eta_exp, dtype=float)

    X = np.zeros((N + 1, 3), dtype=float)
    Y = np.zeros((N + 1, 3), dtype=float)
    E = np.zeros((N + 1, 3), dtype=float)
    E_SHIFT = np.zeros((N + 1, 3), dtype=float)  # e(t) - e(0)
    S = np.zeros((N + 1, 3), dtype=float)
    U = np.zeros((N + 1, 3), dtype=float)
    U_STAR = np.zeros((N + 1, 3), dtype=float)
    RHO = np.zeros((N + 1, 3), dtype=float)
    ETA = np.zeros(N + 1, dtype=float)
    EU_NORM = np.zeros(N + 1, dtype=float)
    DIST_ACT = np.zeros((N + 1, 3), dtype=float)

    X[0] = x0
    Y[0] = y0
    E[0] = e0
    E_SHIFT[0] = np.zeros(3)
    RHO[0] = np.asarray(cfg.rho_init, dtype=float)
    ETA[0] = cfg.eta_init if cfg.variant == "V1_dynamic_eu" else 0.0

    # Precompute solver weights
    if cfg.solver == "pece":
        b_w, a_mid_ode, c_scale_ode = pece_weights(cfg.alpha, dt, N)
        FX = np.zeros((N + 1, 3), dtype=float)
        FY = np.zeros((N + 1, 3), dtype=float)
    elif cfg.solver == "gl":
        w_gl = gl_binomial_weights(cfg.alpha, N + 1)
        w_tail = w_gl[1:]
        h_alpha = dt ** cfg.alpha
        DX = np.zeros((N + 1, 3), dtype=float)
        DY = np.zeros((N + 1, 3), dtype=float)
    else:
        raise ValueError(f"Unknown solver: {cfg.solver}")

    # Precompute RL fractional integral weights of order 1 - alpha (starting strictly from t=0!)
    beta_int = 1.0 - cfg.alpha
    a_mid_rl, c_scale_rl = rl_integral_trapezoidal_weights(beta_int, dt, N)

    int_e = np.zeros(3, dtype=float)
    trigger_steps = []
    e_tk = e0.copy()
    u_hold = np.zeros(3, dtype=float)

    for n in range(N + 1):
        ti = t[n]
        xn = X[n]
        yn = Y[n]
        en = yn - xn
        E[n] = en
        E_SHIFT[n] = en - e0

        if n > 0:
            int_e = int_e + 0.5 * dt * (E[n - 1] + E[n])

        if cfg.variant == "V0_unmodified_trigger":
            # Baseline RL sliding surface: _0 I_t^{1-alpha} e(t) + lambda * int_0^t e(tau) dtau
            rl_int = eval_rl_integral_trap(E, n, beta_int, a_mid_rl, c_scale_rl)
        else:
            # Caputo-compatible M1: _0 I_t^{1-alpha}(e(t) - e(0)) + lambda * int_0^t e(tau) dtau
            rl_int = eval_rl_integral_trap(E_SHIFT, n, beta_int, a_mid_rl, c_scale_rl)

        sn = rl_int + lam_v * int_e
        S[n] = sn
        u_star_n = compute_ideal_control(xn, yn, en, sn, RHO[n], cfg)
        U_STAR[n] = u_star_n

        # Event-triggering evaluation
        if n == 0:
            e_tk = en.copy()
            u_hold = u_star_n.copy()
            trigger_steps.append(0)
        elif cfg.variant == "V0_unmodified_trigger":
            eps_e = float(np.linalg.norm(e_tk - en))
            if eps_e >= cfg.sigma_trig * float(np.linalg.norm(e_tk)) + cfg.delta_0:
                e_tk = en.copy()
                u_hold = u_star_n.copy()
                trigger_steps.append(n)
        elif cfg.variant == "V1_static_eu":
            eu_n = float(np.linalg.norm(u_hold - u_star_n))
            if eu_n >= cfg.sigma_u * float(np.linalg.norm(sn)) + cfg.delta_u:
                e_tk = en.copy()
                u_hold = u_star_n.copy()
                trigger_steps.append(n)
        elif cfg.variant == "V1_dynamic_eu":
            eu_n = float(np.linalg.norm(u_hold - u_star_n))
            lhs = cfg.theta_dyn * (eu_n ** 2 - (cfg.sigma_u ** 2) * float(np.dot(sn, sn)) - cfg.delta_u ** 2)
            if lhs >= ETA[n]:
                e_tk = en.copy()
                u_hold = u_star_n.copy()
                trigger_steps.append(n)
        else:
            raise ValueError(f"Unknown variant: {cfg.variant}")

        U[n] = u_hold
        eu_post = float(np.linalg.norm(u_hold - u_star_n))
        EU_NORM[n] = eu_post

        # Evaluate total actual disturbance Delta_f_hat + d(t) for theoretical bound checks
        ux_n = uncert_fn(xn)
        uy_n = uncert_fn(yn)
        dn = disturb_fn(ti)
        DIST_ACT[n] = (uy_n - ux_n) + dn

        if n == N:
            break

        # Advance the adaptive law via RK2/Heun-compatible Euler (exact positivity preserved)
        drho = gam_v * np.abs(sn) - mu_v * RHO[n]
        RHO[n + 1] = RHO[n] + dt * drho

        # Advance auxiliary dynamic variable eta(t)
        if cfg.variant == "V0_unmodified_trigger":
            eps_e_post = float(np.linalg.norm(e_tk - en))
            deta = -cfg.beta_aux * ETA[n] + (cfg.sigma_trig * float(np.linalg.norm(e_tk)) - eps_e_post)
            ETA[n + 1] = ETA[n] + dt * deta
        elif cfg.variant == "V1_dynamic_eu":
            # Exact Girard-style dynamic variable: dot{eta} = -beta*eta + (1/(2*sigma_u))*(sigma_u^2 ||s||^2 + delta_u^2 - ||e_u||^2)
            deta = -cfg.beta_aux * ETA[n] + (1.0 / (2.0 * cfg.sigma_u)) * (
                (cfg.sigma_u ** 2) * float(np.dot(sn, sn)) + cfg.delta_u ** 2 - eu_post ** 2
            )
            ETA[n + 1] = ETA[n] + dt * deta
        else:
            ETA[n + 1] = 0.0

        # Advance fractional drive and response ODEs
        fx_n = financial_nominal_rhs(xn, cfg.a, cfg.b, cfg.c) + ux_n
        fy_n = financial_nominal_rhs(yn, cfg.a, cfg.b, cfg.c) + uy_n + dn + u_hold

        if cfg.solver == "pece":
            FX[n] = fx_n
            FY[n] = fy_n
            x_pred = x0 + b_w[n::-1] @ FX[: n + 1]
            y_pred = y0 + b_w[n::-1] @ FY[: n + 1]
            fx_pred = financial_nominal_rhs(x_pred, cfg.a, cfg.b, cfg.c) + uncert_fn(x_pred)
            fy_pred = financial_nominal_rhs(y_pred, cfg.a, cfg.b, cfg.c) + uncert_fn(y_pred) + disturb_fn(t[n + 1]) + u_hold
            a0 = c_scale_ode * ((n ** (cfg.alpha + 1.0)) - (n - cfg.alpha) * ((n + 1.0) ** cfg.alpha))
            hx = a0 * FX[0]
            hy = a0 * FY[0]
            if n >= 1:
                hx = hx + (a_mid_ode[n - 1 :: -1] @ FX[1 : n + 1])
                hy = hy + (a_mid_ode[n - 1 :: -1] @ FY[1 : n + 1])
            X[n + 1] = x0 + hx + c_scale_ode * fx_pred
            Y[n + 1] = y0 + hy + c_scale_ode * fy_pred
        else:
            mem_x = w_tail[: n + 1] @ DX[: n + 1][::-1]
            mem_y = w_tail[: n + 1] @ DY[: n + 1][::-1]
            DX[n + 1] = h_alpha * fx_n - mem_x
            DY[n + 1] = h_alpha * fy_n - mem_y
            X[n + 1] = x0 + DX[n + 1]
            Y[n + 1] = y0 + DY[n + 1]

    # Compute exact theoretical Lyapunov V(t) and exponential UUB envelope for V1 variants
    rho_star = (
        np.asarray(rho_true_bound, dtype=float)
        if rho_true_bound is not None
        else np.max(np.abs(DIST_ACT), axis=0)
    )
    V_traj = 0.5 * np.sum(S ** 2, axis=1) + 0.5 * np.sum(((RHO - rho_star[None, :]) ** 2) / gam_v[None, :], axis=1)
    if cfg.variant == "V1_dynamic_eu":
        V_traj = V_traj + ETA
    elif cfg.variant == "V0_unmodified_trigger":
        V_traj = V_traj + 0.5 * (ETA ** 2)

    # Analytical UUB envelope parameters for V1_static_eu and V1_dynamic_eu
    c_rho = float(np.sum((mu_v / (2.0 * gam_v)) * (rho_star ** 2) + (gam_v * (cfg.delta_sat ** 2)) / (32.0 * mu_v)))
    eta_min = float(np.min(eta_v))
    mu_min = float(np.min(mu_v))
    env_ok = None
    V_env = None
    kappa_V = None
    C_total = None
    if cfg.variant == "V1_static_eu" and cfg.sigma_u < eta_min:
        eps0 = 0.5 * (eta_min - cfg.sigma_u)
        c_s = eta_min - cfg.sigma_u - eps0
        kappa_V = min(2.0 * c_s, mu_min)
        C_total = c_rho + (cfg.delta_u ** 2) / (4.0 * eps0)
        V_env = V_traj[0] * np.exp(-kappa_V * t) + (C_total / kappa_V) * (1.0 - np.exp(-kappa_V * t))
        env_ok = bool(np.all(V_traj <= V_env + 1e-4))
    elif cfg.variant == "V1_dynamic_eu" and cfg.sigma_u < eta_min:
        c_s = eta_min - cfg.sigma_u
        kappa_V = min(2.0 * c_s, mu_min, cfg.beta_aux)
        C_total = c_rho + (cfg.delta_u ** 2) / (2.0 * cfg.sigma_u)
        V_env = V_traj[0] * np.exp(-kappa_V * t) + (C_total / kappa_V) * (1.0 - np.exp(-kappa_V * t))
        env_ok = bool(np.all(V_traj <= V_env + 1e-4))

    trig_arr = np.asarray(trigger_steps, dtype=int)
    iet = np.diff(trig_arr) * dt if len(trig_arr) >= 2 else np.array([], dtype=float)
    err_norm = np.linalg.norm(E, axis=1)
    s_norm = np.linalg.norm(S, axis=1)
    u_norm = np.linalg.norm(U, axis=1)
    ss_start = int(round(0.6 * N))

    return {
        "t": t,
        "X": X,
        "Y": Y,
        "E": E,
        "S": S,
        "U": U,
        "RHO": RHO,
        "ETA": ETA,
        "EU_NORM": EU_NORM,
        "V": V_traj,
        "V_env": V_env,
        "trigger_times": t[trig_arr],
        "iet": iet,
        "DIST_ACT": DIST_ACT,
        "metrics": {
            "variant": cfg.variant,
            "solver": cfg.solver,
            "dt": dt,
            "n_steps": N,
            "n_triggers": int(len(trig_arr)),
            "update_saving_pct": round((1.0 - len(trig_arr) / (N + 1)) * 100.0, 3),
            "min_iet": float(np.min(iet)) if len(iet) > 0 else float("inf"),
            "min_iet_over_dt": float(np.min(iet) / dt) if len(iet) > 0 else float("inf"),
            "mean_iet": float(np.mean(iet)) if len(iet) > 0 else float("inf"),
            "max_err_norm": float(np.max(err_norm)),
            "ss_rmse_e": float(np.sqrt(np.mean(err_norm[ss_start:] ** 2))),
            "ss_max_e": float(np.max(err_norm[ss_start:])),
            "ss_max_s": float(np.max(s_norm[ss_start:])),
            "post_burst_max_s": float(np.max(s_norm[t >= 0.75 * cfg.t_final])),
            "post_burst_max_e": float(np.max(err_norm[t >= 0.75 * cfg.t_final])),
            "max_s_norm": float(np.max(s_norm)),
            "max_rho_hat": float(np.max(RHO)),
            "min_rho_hat": float(np.min(RHO)),
            "min_eta": float(np.min(ETA)),
            "final_rho_mean": float(np.mean(RHO[-1])),
            "cum_control_effort": float(np.sum(u_norm) * dt),
            "rho_true_bound": [round(float(v), 4) for v in rho_star],
            "kappa_V": round(float(kappa_V), 5) if kappa_V is not None else None,
            "C_total": round(float(C_total), 5) if C_total is not None else None,
            "theoretical_s_uub": round(float(np.sqrt(2.0 * C_total / kappa_V)), 4) if kappa_V is not None else None,
            "lyapunov_envelope_holds": env_ok,
        },
    }


def compute_dual_uub_bounds(cfg: ControlConfig, rho_bound: np.ndarray) -> dict:
    """Compute exact Two-Stage Dual-Bound UUB ultimate bounds for V1_static_eu and V1_dynamic_eu.

    Stage 1 (Composite V):
      Proves global boundedness, rho_hat_i(t) >= 0, eta(t) >= 0, and composite bound s_uub_V.
    Stage 2 (Decoupled Weighted (s, eta)-ISS + Exact Signed Saturation + Monotone limsup Iteration):
      Uses -rho_hat_i * s_i * sat(s_i / delta) <= 0 and exact zero-slack identity:
        rho_i |s_i| - kappa_i s_i sat(s_i/delta) <= (rho_i - kappa_i)|s_i| + (kappa_i * delta)/4  (all rho_i <= kappa_i)
        or <= (rho_i - kappa_i)_+ |s_i| + min(rho_i, kappa_i)^2 * delta / (4*kappa_i)             (general rho_i)
      with proof-only Lyapunov weight w_eta > 0 on W = 0.5||s||^2 + w_eta*eta (zero controller change)
      followed by monotone limsup contraction between dot{eta} and s^T dot{s}.
    Returns exact dual bound s_uub_dual = min(s_uub_V, s_uub_decoupled_iter).
    """
    rho_vec = np.asarray(rho_bound, dtype=float)
    eta_m = float(np.min(cfg.eta_exp))
    kap_v = np.asarray(cfg.kappa_sw, dtype=float)
    gam_v = np.asarray(cfg.gamma_ad, dtype=float)
    mu_v = np.asarray(cfg.mu_sigma, dtype=float)
    mu_min = float(np.min(mu_v))
    sig_u = float(cfg.sigma_u)
    del_u = float(cfg.delta_u)
    delta = float(cfg.delta_sat)
    beta = float(cfg.beta_aux)
    theta_t = float(cfg.theta_dyn)

    if sig_u >= eta_m:
        raise ValueError("Require sigma_u < min(eta_exp).")

    # --- Stage 1: Exact Composite-V Bound (optimize eps0 in M3a for fairness!) ---
    c_rho = float(np.sum((mu_v / (2.0 * gam_v)) * (rho_vec ** 2) + (gam_v * (delta ** 2)) / (32.0 * mu_v)))
    if cfg.variant == "V1_static_eu":
        # Original midpoint eps0 = 0.5*(eta_m - sig_u) AND optimal eps0 over (0, eta_m - sig_u)
        eps0_mid = 0.5 * (eta_m - sig_u)
        kV_mid = min(2.0 * (eta_m - sig_u - eps0_mid), mu_min)
        C_mid = c_rho + (del_u ** 2) / (4.0 * eps0_mid)
        s_V_orig = float(np.sqrt(2.0 * C_mid / kV_mid))
        s_V_opt = s_V_orig
        for eps0 in np.linspace(0.02 * (eta_m - sig_u), 0.98 * (eta_m - sig_u), 193):
            kV = min(2.0 * (eta_m - sig_u - eps0), mu_min)
            C0 = c_rho + (del_u ** 2) / (4.0 * eps0)
            cand = float(np.sqrt(2.0 * C0 / kV))
            if cand < s_V_opt:
                s_V_opt = cand
    else:
        # Dynamic M3b: optimize proof-only weight w_e > 0 on eta inside V = 0.5||s||^2 + sum (1/2g)tilde_rho^2 + w_e*eta!
        kV_orig = min(2.0 * (eta_m - sig_u), mu_min, beta)
        C_orig = c_rho + (del_u ** 2) / (2.0 * sig_u)
        s_V_orig = float(np.sqrt(2.0 * C_orig / kV_orig))
        s_V_opt = s_V_orig
        for w_e in np.linspace(0.05, 2.5, 246):
            eff_eta = eta_m - 0.5 * sig_u * (w_e + 1.0 / w_e)
            if eff_eta <= 1e-4:
                continue
            kV = min(2.0 * eff_eta, mu_min, beta)
            C0 = c_rho + w_e * (del_u ** 2) / (2.0 * sig_u)
            cand = float(np.sqrt(2.0 * C0 / kV))
            if cand < s_V_opt:
                s_V_opt = cand

    # --- Stage 2: Exact Signed-Saturation Decoupled (s, eta)-ISS + Monotone limsup Contraction ---
    # Two exact zero-slack linear-plus-constant upper envelopes for sum_i [rho_i|s_i| - kap_i s_i sat(s_i/delta)]:
    # Envelope 1 (always valid): m_lin_1 = ||(rho - kap)_+||_2, c_sat_1 = sum_i [min(rho_i, kap_i)^2 * delta / (4*kap_i)]
    rem_pos = np.maximum(rho_vec - kap_v, 0.0)
    m_lin_1 = float(np.linalg.norm(rem_pos))
    c_sat_1 = float(np.sum((np.minimum(rho_vec, kap_v) ** 2) * delta / (4.0 * kap_v)))
    # Envelope 2 (valid when all rho_i <= kap_i; preserves stabilizing -min(kap_i - rho_i)||s||_2):
    envelopes = [(m_lin_1, c_sat_1)]
    if np.all(rho_vec <= kap_v):
        m_lin_2 = -float(np.min(kap_v - rho_vec))
        c_sat_2 = float(np.sum(kap_v * delta / 4.0))
        envelopes.append((m_lin_2, c_sat_2))

    s_decoupled_best = float("inf")
    eta_bar_best = 0.0
    w_eta_best = 1.0

    if cfg.variant == "V1_static_eu":
        for m_lin, c_sat in envelopes:
            a_q = eta_m - sig_u
            b_q = -(m_lin + del_u)
            c_q = -c_sat
            r_pos = (-b_q + float(np.sqrt(max(0.0, b_q * b_q - 4.0 * a_q * c_q)))) / (2.0 * a_q)
            if r_pos < s_decoupled_best:
                s_decoupled_best = r_pos
    else:
        for m_lin, c_sat in envelopes:
            # 2a. Weighted decoupled Lyapunov W = 0.5||s||^2 + w_e*eta (pure Stage-2 bound)
            s_W = float("inf")
            w_best_local = 1.0
            for w_e in np.linspace(0.05, 2.5, 246):
                eff_eta = eta_m - 0.5 * sig_u * (w_e + 1.0 / w_e)
                if eff_eta <= 0.05:
                    continue
                if m_lin <= 0.0:
                    C_W = c_sat + w_e * (del_u ** 2) / (2.0 * sig_u)
                    k_W = min(2.0 * eff_eta, beta)
                    cand = float(np.sqrt(2.0 * C_W / k_W))
                    if cand < s_W:
                        s_W = cand
                        w_best_local = float(w_e)
                else:
                    for th in np.linspace(0.04, 0.96, 47):
                        C_W = (m_lin ** 2) / (4.0 * th * eff_eta) + c_sat + w_e * (del_u ** 2) / (2.0 * sig_u)
                        k_W = min(2.0 * (1.0 - th) * eff_eta, beta)
                        cand = float(np.sqrt(2.0 * C_W / k_W))
                        if cand < s_W:
                            s_W = cand
                            w_best_local = float(w_e)
            # 2b. Monotone limsup contraction starting from s_cur = s_W
            s_cur = s_W
            eta_bar = (0.5 * sig_u * (s_cur ** 2) + (del_u ** 2) / (2.0 * sig_u)) / beta
            for _ in range(40):
                eta_bar = (0.5 * sig_u * (s_cur ** 2) + (del_u ** 2) / (2.0 * sig_u)) / beta
                eff_du = float(np.sqrt(del_u ** 2 + eta_bar / theta_t))
                a_q = eta_m - sig_u
                b_q = -(m_lin + eff_du)
                c_q = -c_sat
                s_new = (-b_q + float(np.sqrt(max(0.0, b_q * b_q - 4.0 * a_q * c_q)))) / (2.0 * a_q)
                if s_new < s_cur - 1e-10:
                    s_cur = s_new
                else:
                    break
            if s_cur < s_decoupled_best:
                s_decoupled_best = s_cur
                eta_bar_best = float((0.5 * sig_u * (s_cur ** 2) + (del_u ** 2) / (2.0 * sig_u)) / beta)
                w_eta_best = w_best_local

    s_dual = min(s_V_opt, s_decoupled_best)

    # --- Explicit Synchronization Error Certificate via Lemma 2 ---
    # Compute M_sdot_inf and resulting ||e||_2 ultimate bound for BOTH single-stage s_V_orig and s_dual!
    lam_v = np.asarray(cfg.lam, dtype=float)
    eta_v = np.asarray(cfg.eta_exp, dtype=float)
    alpha_c = float(cfg.alpha)
    C_alpha = (2.0 ** alpha_c) / (float(gamma(alpha_c + 1.0)) * ((1.0 - alpha_c) ** (1.0 - alpha_c)))

    def _err_cert(s_bar: float, eta_bar_val: float) -> dict:
        rho_hat_bar = (gam_v / mu_v) * s_bar
        if cfg.variant == "V1_static_eu":
            eu_bar = sig_u * s_bar + del_u
        else:
            eu_bar = sig_u * s_bar + float(np.sqrt(del_u ** 2 + max(0.0, eta_bar_val) / theta_t))
        sat_fac = min(1.0, s_bar / delta)
        m_sdot_vec = rho_vec + (rho_hat_bar + kap_v) * sat_fac + eta_v * s_bar + eu_bar
        e_comp = np.minimum(m_sdot_vec / lam_v, C_alpha * (s_bar ** alpha_c) * (m_sdot_vec ** (1.0 - alpha_c)))
        return {
            "rho_hat_inf_max": round(float(np.max(rho_hat_bar)), 4),
            "M_sdot_inf_max": round(float(np.max(m_sdot_vec)), 4),
            "e_uub_l2": round(float(np.linalg.norm(e_comp)), 4),
        }

    eta_bar_V = (0.5 * sig_u * (s_V_orig ** 2) + (del_u ** 2) / (2.0 * sig_u)) / beta if cfg.variant != "V1_static_eu" else 0.0
    eta_bar_dual = (0.5 * sig_u * (s_dual ** 2) + (del_u ** 2) / (2.0 * sig_u)) / beta if cfg.variant != "V1_static_eu" else 0.0
    e_single = _err_cert(s_V_orig, eta_bar_V)
    e_dual = _err_cert(s_dual, eta_bar_dual)

    return {
        "s_uub_composite_orig": round(s_V_orig, 4),
        "s_uub_composite_opt": round(s_V_opt, 4),
        "s_uub_decoupled_iter": round(s_decoupled_best, 4),
        "s_uub_dual": round(s_dual, 4),
        "tightening_factor_vs_orig": round(s_V_orig / max(s_dual, 1e-12), 2),
        "eta_bar_inf": round(eta_bar_best, 5),
        "w_eta_opt": round(w_eta_best, 3),
        "rho_hat_inf_single": e_single["rho_hat_inf_max"],
        "rho_hat_inf_dual": e_dual["rho_hat_inf_max"],
        "M_sdot_inf_single": e_single["M_sdot_inf_max"],
        "M_sdot_inf_dual": e_dual["M_sdot_inf_max"],
        "e_uub_single": e_single["e_uub_l2"],
        "e_uub_dual": e_dual["e_uub_l2"],
        "e_tightening_factor": round(e_single["e_uub_l2"] / max(e_dual["e_uub_l2"], 1e-12), 2),
    }


def compute_volterra_t_min_bound(
    cfg: ControlConfig,
    X: np.ndarray,
    Y: np.ndarray,
    E: np.ndarray,
    S: np.ndarray,
    RHO: np.ndarray,
    DIST_ACT: np.ndarray,
    U: np.ndarray,
    start_idx: int = 0,
) -> dict:
    """Evaluate exact Lemma 3 Volterra-Holder constants (A1, A2) and T_min on [start_idx:].

    Evaluates Lipschitz constants of u*(x, y, s, rho_hat) and RHS bounds M_x, M_y, M_sdot, M_rhodot
    directly on the compact set visited by the trajectory segment [start_idx:], enabling
    transparent comparison between global transient bounds (start_idx=0) and effective-attractor
    steady-state bounds (start_idx = post-transient), directly following Hamdi et al. (2026).
    """
    Xs = X[start_idx:]
    Ys = Y[start_idx:]
    Es = E[start_idx:]
    Ss = S[start_idx:]
    Rs = RHO[start_idx:]
    Ds = DIST_ACT[start_idx:]
    Us = U[start_idx:]

    lam_v = np.asarray(cfg.lam, dtype=float)
    kap_v = np.asarray(cfg.kappa_sw, dtype=float)
    eta_v = np.asarray(cfg.eta_exp, dtype=float)
    gam_v = np.asarray(cfg.gamma_ad, dtype=float)
    mu_v = np.asarray(cfg.mu_sigma, dtype=float)

    # Exact RHS norms along segment: M_x = max ||f(x) + Delta_f(x)||, M_y = max ||f(y) + Delta_f(y) + d + u||
    fx_norms = []
    fy_norms = []
    sdot_norms = []
    rhodot_norms = []
    for k in range(len(Xs)):
        fx = financial_nominal_rhs(Xs[k], cfg.a, cfg.b, cfg.c) + default_uncertainty(Xs[k], 1.0)
        fy = financial_nominal_rhs(Ys[k], cfg.a, cfg.b, cfg.c) + default_uncertainty(Xs[k], 1.0) + Ds[k] + Us[k]
        fx_norms.append(float(np.linalg.norm(fx)))
        fy_norms.append(float(np.linalg.norm(fy)))
        sdot = (fy - fx) + lam_v * Es[k]
        sdot_norms.append(float(np.linalg.norm(sdot)))
        rhodot = gam_v * np.abs(Ss[k]) - mu_v * Rs[k]
        rhodot_norms.append(float(np.linalg.norm(rhodot)))

    M_x = max(fx_norms)
    M_y = max(fy_norms)
    M_sdot = max(sdot_norms)
    M_rhodot = max(rhodot_norms)

    # Exact decoupled Jacobians: since -F_e(e,x,y) - Lambda*e = -(f_nom(y)+Lambda*y) + (f_nom(x)+Lambda*x),
    # du*/dy = -(Df_nom(y) + Lambda) and du*/dx = +(Df_nom(x) + Lambda)!
    # Maximize spectral norm over bounding box of visited (x, y) states (exact over convex hull):
    max_x1 = float(np.max(np.abs(Xs[:, 0])))
    max_x2 = float(np.max(np.abs(Xs[:, 1])))
    max_y1 = float(np.max(np.abs(Ys[:, 0])))
    max_y2 = float(np.max(np.abs(Ys[:, 1])))

    J_y_abs = np.array(
        [
            [max_y2 + abs(cfg.a - lam_v[0]), max_y1, 1.0],
            [2.0 * max_y1, abs(lam_v[1] - cfg.b), 0.0],
            [1.0, 0.0, abs(lam_v[2] - cfg.c)],
        ],
        dtype=float,
    )
    J_x_abs = np.array(
        [
            [max_x2 + abs(cfg.a - lam_v[0]), max_x1, 1.0],
            [2.0 * max_x1, abs(lam_v[1] - cfg.b), 0.0],
            [1.0, 0.0, abs(lam_v[2] - cfg.c)],
        ],
        dtype=float,
    )
    L_y = float(np.linalg.norm(J_y_abs, 2))
    L_x = float(np.linalg.norm(J_x_abs, 2))
    L_s = float(np.max(eta_v + (np.max(Rs, axis=0) + kap_v) / cfg.delta_sat))
    L_rho = 1.0

    # Volterra alpha-Holder constant: ||x(t)-x(t_k)|| <= (2 / Gamma(alpha+1)) M_x (t-t_k)^alpha
    volterra_fac = 2.0 / float(gamma(cfg.alpha + 1.0))
    A1 = volterra_fac * (L_x * M_x + L_y * M_y)
    A2 = L_s * M_sdot + L_rho * M_rhodot
    # Exact root of A1 * tau^alpha + A2 * tau = delta_u (asymptotic limit when start_idx > 0; global when start_idx == 0)
    t_min_simple = min(1.0, (cfg.delta_u / (A1 + A2)) ** (1.0 / cfg.alpha)) if cfg.delta_u > 0 else 0.0
    def _solve_root(eval_fn):
        if cfg.delta_u <= 0:
            return 0.0
        lo, hi = 0.0, max(1.0, (cfg.delta_u / max(A2, 1e-12)))
        while eval_fn(hi) < cfg.delta_u:
            hi *= 2.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if eval_fn(mid) < cfg.delta_u:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t_min_exact_root = _solve_root(lambda tau: A1 * (tau ** cfg.alpha) + A2 * tau)

    # History-aware post-transient Volterra-Holder certificate (explicitly retaining [0, T_tr] early-memory tail!)
    hist_aware = {}
    if start_idx > 0:
        T_tr = float(start_idx) * cfg.dt
        fx_g = [float(np.linalg.norm(financial_nominal_rhs(X[k], cfg.a, cfg.b, cfg.c) + default_uncertainty(X[k], 1.0))) for k in range(start_idx + 1)]
        fy_g = [float(np.linalg.norm(financial_nominal_rhs(Y[k], cfg.a, cfg.b, cfg.c) + default_uncertainty(X[k], 1.0) + DIST_ACT[k] + U[k])) for k in range(start_idx + 1)]
        M_x_glob = max(M_x, max(fx_g))
        M_y_glob = max(M_y, max(fy_g))
        dM_x = max(0.0, M_x_glob - M_x)
        dM_y = max(0.0, M_y_glob - M_y)
        mem_coeff = (L_x * dM_x + L_y * dM_y) / float(gamma(cfg.alpha + 1.0))

        def _psi(tk_val: float, tau_val: float) -> float:
            # Exact positive memory tail: [tk^a - (tk-Ttr)^a] - [(tk+tau)^a - (tk+tau-Ttr)^a]
            al = cfg.alpha
            return (tk_val ** al - (tk_val - T_tr) ** al) - ((tk_val + tau_val) ** al - (tk_val + tau_val - T_tr) ** al)

        for tag, tk_val in [
            ("tk_Ttr_plus_1", T_tr + 1.0),
            ("tk_1p5_Ttr", 1.5 * T_tr),
            ("tk_2p0_Ttr", 2.0 * T_tr),
            ("tk_5p0_Ttr", 5.0 * T_tr),
        ]:
            tau_h = _solve_root(lambda tau, tkv=tk_val: A1 * (tau ** cfg.alpha) + A2 * tau + mem_coeff * _psi(tkv, tau))
            hist_aware[tag] = {"t_k": round(tk_val, 3), "tau_star_history_aware": round(tau_h, 6)}
        hist_aware["T_tr"] = round(T_tr, 3)
        hist_aware["M_x_glob"] = round(M_x_glob, 4)
        hist_aware["M_y_glob"] = round(M_y_glob, 4)
        hist_aware["tau_star_asymptotic_limit"] = round(t_min_exact_root, 6)

    out_d = {
        "M_x": round(M_x, 4),
        "M_y": round(M_y, 4),
        "M_sdot": round(M_sdot, 4),
        "M_rhodot": round(M_rhodot, 4),
        "L_x": round(L_x, 4),
        "L_y": round(L_y, 4),
        "L_s": round(L_s, 4),
        "A1": round(A1, 4),
        "A2": round(A2, 4),
        "T_min_simple": round(t_min_simple, 6),
        "T_min_exact_root": round(t_min_exact_root, 6),
    }
    if hist_aware:
        out_d["history_aware_post_transient"] = hist_aware
    return out_d
