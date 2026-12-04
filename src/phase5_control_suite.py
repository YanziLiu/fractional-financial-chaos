"""Phase 5 Control Experiment Suite:
  1. Strictly fair 6-way drive-response synchronization ablation (C0..C5 + V0) under
     identical (dt, T), uncertainty, and disturbance, supporting both PECE and full-GL solvers.
  2. Real official US & China historical crisis disturbance waveform extractor
     (both Matched-Amplitude and Empirical-Scale modes; zero look-ahead, zero cherry-picking).
  3. Independent Exploratory Study: True economic equilibrium E+ stabilization
     (Full-State ET-ASMC vs Single-Input Interest-Rate-Only ET-ASMC), strictly separated
     from drive-response chaos synchronization.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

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
from src.fractional_solvers import (
    eval_rl_integral_trap,
    gl_binomial_weights,
    pece_weights,
    rl_integral_trapezoidal_weights,
)


def positive_equilibrium(a: float, b: float, c: float) -> np.ndarray:
    """Exact positive-rate economic equilibrium E+ = (x*, y*, z*) of Ma-Chen financial system.
       Exists iff 1 - b*(a + 1/c) > 0.
    """
    y_star = a + 1.0 / c
    rad = 1.0 - b * y_star
    if rad <= 0.0:
        raise ValueError(f"E+ does not exist for (a={a}, b={b}, c={c}): 1 - b*(a+1/c) = {rad:.4f} <= 0")
    x_star = math.sqrt(rad)
    z_star = -x_star / c
    return np.array([x_star, y_star, z_star], dtype=float)


def simulate_sync_ablation_variant(
    cfg: ControlConfig,
    mode: str,
    uncert_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    disturb_fn: Optional[Callable[[float], np.ndarray]] = None,
    linear_pd_gain: Tuple[float, float, float] = (6.0, 6.0, 6.0),
    rho_true_bound: Optional[np.ndarray] = None,
    periodic_stride: int = 33,
) -> dict:
    """Run one of the strictly fair synchronization variants under identical (dt, T) & disturbance:
       - C0_OpenLoop           : u(t) == 0
       - C1_Tuned_Linear_PD    : continuous tuned linear error feedback u(t) = -K_lin * e(t)
       - C2_Continuous_ASMC    : continuous time-triggered adaptive SMC
       - C2p_Periodic_ASMC     : equal-budget periodic sampled-data ASMC (updates every periodic_stride steps)
       - C3_FixedGain_StaticET : fixed-gain static ET-SMC (gamma_ad=0, rho_init=0)
       - C4_V1_Static_ET_ASMC  : linear-threshold static actuator-side ET-ASMC (||e_u|| >= sigma_u||s|| + delta_u)
       - C4q_QuadStatic_ET_ASMC: quadratic-threshold static ET-ASMC (||e_u||^2 >= sigma_u^2||s||^2 + delta_u^2; exact eta=0 ablation)
       - C5_V1_Dynamic_ET_ASMC : active Girard-style dynamic ET-ASMC
       - V0_Unmodified_Trigger      : verbatim unmodified state-trigger scheme
    """
    if mode in ("C4_V1_Static_ET_ASMC", "C5_V1_Dynamic_ET_ASMC", "V0_Unmodified_Trigger"):
        v_map = {
            "C4_V1_Static_ET_ASMC": "V1_static_eu",
            "C5_V1_Dynamic_ET_ASMC": "V1_dynamic_eu",
            "V0_Unmodified_Trigger": "V0_unmodified_trigger",
        }
        c2 = ControlConfig(**{**cfg.__dict__, "variant": v_map[mode]})
        res = simulate_sync_control(c2, uncert_fn=uncert_fn, disturb_fn=disturb_fn, rho_true_bound=rho_true_bound)
        err_n = np.linalg.norm(res["E"], axis=1)
        u_n = np.linalg.norm(res["U"], axis=1)
        res["metrics"]["variant"] = mode
        res["metrics"]["full_rmse_e"] = float(np.sqrt(np.mean(err_n ** 2)))
        res["metrics"]["rms_control_effort"] = float(np.sqrt(np.mean(u_n ** 2)))
        return res
    if mode == "C3_FixedGain_StaticET":
        c2 = ControlConfig(
            **{
                **cfg.__dict__,
                "variant": "V1_static_eu",
                "gamma_ad": (0.0, 0.0, 0.0),
                "mu_sigma": (0.15, 0.15, 0.15),
                "rho_init": (0.0, 0.0, 0.0),
            }
        )
        # Note: gamma_ad=0 makes composite V_traj divide by 0 in simulate_sync_control; handle cleanly below!
        pass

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
    gam_v = np.zeros(3, dtype=float) if mode == "C3_FixedGain_StaticET" else np.asarray(cfg.gamma_ad, dtype=float)
    mu_v = np.asarray(cfg.mu_sigma, dtype=float)
    k_lin = np.asarray(linear_pd_gain, dtype=float)

    X = np.zeros((N + 1, 3), dtype=float)
    Y = np.zeros((N + 1, 3), dtype=float)
    E = np.zeros((N + 1, 3), dtype=float)
    E_SHIFT = np.zeros((N + 1, 3), dtype=float)
    S = np.zeros((N + 1, 3), dtype=float)
    U = np.zeros((N + 1, 3), dtype=float)
    RHO = np.zeros((N + 1, 3), dtype=float)
    DIST_ACT = np.zeros((N + 1, 3), dtype=float)

    X[0], Y[0], E[0] = x0, y0, e0
    RHO[0] = np.zeros(3, dtype=float) if mode == "C3_FixedGain_StaticET" else np.asarray(cfg.rho_init, dtype=float)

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

    beta_int = 1.0 - cfg.alpha
    a_mid_rl, c_scale_rl = rl_integral_trapezoidal_weights(beta_int, dt, N)
    int_e = np.zeros(3, dtype=float)
    trigger_steps = []
    u_hold = np.zeros(3, dtype=float)

    for n in range(N + 1):
        ti = t[n]
        xn, yn = X[n], Y[n]
        en = yn - xn
        E[n] = en
        E_SHIFT[n] = en - e0
        if n > 0:
            int_e = int_e + 0.5 * dt * (E[n - 1] + E[n])
        rl_int = eval_rl_integral_trap(E_SHIFT, n, beta_int, a_mid_rl, c_scale_rl)
        sn = rl_int + lam_v * int_e
        S[n] = sn

        if mode == "C0_OpenLoop":
            u_hold = np.zeros(3, dtype=float)
        elif mode == "C1_Tuned_Linear_PD":
            u_hold = -k_lin * en
            trigger_steps.append(n)
        elif mode == "C2_Continuous_ASMC":
            u_hold = compute_ideal_control(xn, yn, en, sn, RHO[n], cfg)
            trigger_steps.append(n)
        elif mode == "C2p_Periodic_ASMC":
            if n == 0 or (n % periodic_stride == 0):
                u_hold = compute_ideal_control(xn, yn, en, sn, RHO[n], cfg)
                trigger_steps.append(n)
        elif mode == "C3_FixedGain_StaticET":
            u_star_n = compute_ideal_control(xn, yn, en, sn, np.zeros(3, dtype=float), cfg)
            if n == 0:
                u_hold = u_star_n.copy()
                trigger_steps.append(0)
            else:
                eu_n = float(np.linalg.norm(u_hold - u_star_n))
                if eu_n >= cfg.sigma_u * float(np.linalg.norm(sn)) + cfg.delta_u:
                    u_hold = u_star_n.copy()
                    trigger_steps.append(n)
        elif mode == "C4q_QuadStatic_ET_ASMC":
            u_star_n = compute_ideal_control(xn, yn, en, sn, RHO[n], cfg)
            if n == 0:
                u_hold = u_star_n.copy()
                trigger_steps.append(0)
            else:
                eu_n = float(np.linalg.norm(u_hold - u_star_n))
                if (eu_n ** 2) >= (cfg.sigma_u ** 2) * float(np.dot(sn, sn)) + (cfg.delta_u ** 2):
                    u_hold = u_star_n.copy()
                    trigger_steps.append(n)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        U[n] = u_hold
        ux_n = uncert_fn(xn)
        uy_n = uncert_fn(yn)
        dn = disturb_fn(ti)
        DIST_ACT[n] = (uy_n - ux_n) + dn

        if n == N:
            break

        if mode in ("C2_Continuous_ASMC", "C2p_Periodic_ASMC", "C4q_QuadStatic_ET_ASMC"):
            RHO[n + 1] = RHO[n] + dt * (gam_v * np.abs(sn) - mu_v * RHO[n])

        fx_n = financial_nominal_rhs(xn, cfg.a, cfg.b, cfg.c) + ux_n
        fy_n = financial_nominal_rhs(yn, cfg.a, cfg.b, cfg.c) + uy_n + dn + u_hold

        if cfg.solver == "pece":
            FX[n], FY[n] = fx_n, fy_n
            x_pred = x0 + b_w[n::-1] @ FX[: n + 1]
            y_pred = y0 + b_w[n::-1] @ FY[: n + 1]
            fx_pred = financial_nominal_rhs(x_pred, cfg.a, cfg.b, cfg.c) + uncert_fn(x_pred)
            fy_pred = financial_nominal_rhs(y_pred, cfg.a, cfg.b, cfg.c) + uncert_fn(y_pred) + disturb_fn(t[n + 1]) + u_hold
            a0 = c_scale_ode * ((n ** (cfg.alpha + 1.0)) - (n - cfg.alpha) * ((n + 1.0) ** cfg.alpha))
            hx, hy = a0 * FX[0], a0 * FY[0]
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

    trig_arr = np.asarray(trigger_steps, dtype=int)
    iet = np.diff(trig_arr) * dt if len(trig_arr) >= 2 else np.array([], dtype=float)
    err_norm = np.linalg.norm(E, axis=1)
    s_norm = np.linalg.norm(S, axis=1)
    u_norm = np.linalg.norm(U, axis=1)
    ss_start = int(round(0.6 * N))
    rho_star = (
        np.asarray(rho_true_bound, dtype=float)
        if rho_true_bound is not None
        else np.max(np.abs(DIST_ACT), axis=0)
    )

    return {
        "t": t,
        "X": X,
        "Y": Y,
        "E": E,
        "S": S,
        "U": U,
        "RHO": RHO,
        "DIST_ACT": DIST_ACT,
        "trigger_times": t[trig_arr] if len(trig_arr) > 0 else np.array([], dtype=float),
        "iet": iet,
        "metrics": {
            "variant": mode,
            "solver": cfg.solver,
            "dt": dt,
            "n_steps": N,
            "n_triggers": int(len(trig_arr)),
            "update_saving_pct": round((1.0 - len(trig_arr) / (N + 1)) * 100.0, 3) if mode != "C0_OpenLoop" else 100.0,
            "min_iet": float(np.min(iet)) if len(iet) > 0 else float("inf"),
            "min_iet_over_dt": float(np.min(iet) / dt) if len(iet) > 0 else float("inf"),
            "mean_iet": float(np.mean(iet)) if len(iet) > 0 else float("inf"),
            "full_rmse_e": float(np.sqrt(np.mean(err_norm ** 2))),
            "max_err_norm": float(np.max(err_norm)),
            "ss_rmse_e": float(np.sqrt(np.mean(err_norm[ss_start:] ** 2))),
            "ss_max_e": float(np.max(err_norm[ss_start:])),
            "ss_max_s": float(np.max(s_norm[ss_start:])),
            "max_s_norm": float(np.max(s_norm)),
            "max_rho_hat": float(np.max(RHO)),
            "cum_control_effort": float(np.sum(u_norm) * dt),
            "rms_control_effort": float(np.sqrt(np.mean(u_norm ** 2))),
            "rho_true_bound": [round(float(v), 4) for v in rho_star],
        },
    }


def build_historical_shock_waveform(
    df: pd.DataFrame,
    cols: list,
    start_date: str,
    end_date: str,
    t_final: float,
    mode: str = "matched_peak",
    matched_peak_norm: float = 2.0,
    empirical_global_scale: float = 0.65,
) -> Tuple[Callable[[float], np.ndarray], dict]:
    """Build a continuous-time external disturbance function d(t) in R^3 directly from
       official Phase-4 cleaned quarterly macro series.

    Computes full-sample standardized quarterly innovations (first differences / full-sample SD)
    so all 3 macro channels (rate, credit/inv, inflation) share dimensionless sigma units.
    Supports:
      - mode='matched_peak'    : normalizes peak Euclidean norm to exact matched_peak_norm
                                 (zero amplitude confounding across US vs CN crises)
      - mode='empirical_scale' : multiplies raw standardized innovations by a single common
                                 empirical_global_scale across ALL crises (preserves true relative intensity).
    """
    full_sub = df[cols].dropna()
    diffs_all = full_sub.diff().dropna()
    sd_all = diffs_all.std(ddof=1).values
    sd_all = np.where(sd_all < 1e-12, 1.0, sd_all)
    z_all = diffs_all.values / sd_all[None, :]
    z_df = pd.DataFrame(z_all, index=diffs_all.index, columns=cols)

    win = z_df.loc[start_date:end_date]
    if len(win) < 6:
        raise ValueError(f"Window {start_date}..{end_date} too short ({len(win)} quarters)")

    raw_mat = win.values.astype(float)
    raw_peak = float(np.max(np.linalg.norm(raw_mat, axis=1)))
    raw_rms = float(np.sqrt(np.mean(np.sum(raw_mat ** 2, axis=1))))

    if mode == "matched_peak":
        scale = matched_peak_norm / max(raw_peak, 1e-12)
    elif mode == "empirical_scale":
        scale = empirical_global_scale
    else:
        raise ValueError(f"Unknown shock mode: {mode}")

    mat = raw_mat * scale
    # Place shock waveform on [t_pad, t_final - t_pad] with smooth zero taper at endpoints
    n_q = len(mat)
    t_pad = 2.0
    t_knots = np.linspace(t_pad, t_final - t_pad, n_q)

    def d_fn(ti: float) -> np.ndarray:
        if ti <= t_knots[0] or ti >= t_knots[-1]:
            return np.zeros(3, dtype=float)
        return np.array(
            [
                float(np.interp(ti, t_knots, mat[:, 0])),
                float(np.interp(ti, t_knots, mat[:, 1])),
                float(np.interp(ti, t_knots, mat[:, 2])),
            ],
            dtype=float,
        )

    meta = {
        "n_quarters": int(n_q),
        "actual_start": win.index[0].strftime("%Y-%m-%d"),
        "actual_end": win.index[-1].strftime("%Y-%m-%d"),
        "raw_peak_l2": round(raw_peak, 4),
        "raw_rms_l2": round(raw_rms, 4),
        "applied_scale": round(scale, 4),
        "applied_peak_l2": round(float(np.max(np.linalg.norm(mat, axis=1))), 4),
        "applied_rms_l2": round(float(np.sqrt(np.mean(np.sum(mat ** 2, axis=1)))), 4),
    }
    return d_fn, meta


def simulate_equilibrium_stabilization(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x_init: np.ndarray,
    dt: float = 0.005,
    t_final: float = 30.0,
    actuation: str = "full_3ch_dynamic_et",  # uncontrolled | full_3ch_dynamic_et | single_u1_dynamic_et | single_u1_linear
    disturb_fn: Optional[Callable[[float], np.ndarray]] = None,
    lam: Tuple[float, float, float] = (2.5, 2.5, 2.5),
    kappa_sw: Tuple[float, float, float] = (0.35, 0.35, 0.35),
    eta_exp: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    delta_sat: float = 0.08,
    gamma_ad: Tuple[float, float, float] = (1.5, 1.5, 1.5),
    mu_sigma: Tuple[float, float, float] = (0.15, 0.15, 0.15),
    sigma_u: float = 0.60,
    delta_u: float = 0.12,
    beta_aux: float = 1.0,
    theta_dyn: float = 0.5,
    eta_init: float = 0.4,
    solver: str = "pece",
) -> dict:
    """Exploratory Study: Stabilization directly to the TRUE positive-rate
       economic equilibrium E+ = (x*, y*, z*) with NO chaotic reference trajectory.

    Exact error dynamics around E+ (since _0^C D_t^alpha E+ == 0):
      _0^C D_t^alpha e1 = e3 + (1/c)*e1 + x* * e2 + e1*e2 + d1 + u1
      _0^C D_t^alpha e2 = -2*x* * e1 - b*e2 - e1^2        + d2 + u2
      _0^C D_t^alpha e3 = -e1 - c*e3                      + d3 + u3

    Compares:
      - uncontrolled        : u == 0
      - full_3ch_dynamic_et : 3-channel dynamic ET-ASMC (Monetary u1 + Macroprudential u2 + Price u3)
      - single_u1_dynamic_et: Single-input interest-rate-only dynamic ET-ASMC (u2 == u3 == 0!),
                              exploiting globally Mittag-Leffler stable (e2, e3) zero dynamics!
      - single_u1_linear    : Single-input tuned linear rate rule u1 = -k1*e1 - k2*e2 - k3*e3 (u2==u3==0).
    """
    if disturb_fn is None:
        disturb_fn = lambda ti: np.zeros(3, dtype=float)

    E_plus = positive_equilibrium(a, b, c)
    x_star = float(E_plus[0])
    x0 = np.asarray(x_init, dtype=float)
    e0 = x0 - E_plus

    N = int(round(t_final / dt))
    t = np.arange(N + 1, dtype=float) * dt
    lam_v = np.asarray(lam, dtype=float)
    kap_v = np.asarray(kappa_sw, dtype=float)
    eta_v = np.asarray(eta_exp, dtype=float)
    gam_v = np.asarray(gamma_ad, dtype=float)
    mu_v = np.asarray(mu_sigma, dtype=float)

    X = np.zeros((N + 1, 3), dtype=float)
    E = np.zeros((N + 1, 3), dtype=float)
    E_SHIFT = np.zeros((N + 1, 3), dtype=float)
    S = np.zeros((N + 1, 3), dtype=float)
    U = np.zeros((N + 1, 3), dtype=float)
    RHO = np.zeros((N + 1, 3), dtype=float)
    ETA = np.zeros(N + 1, dtype=float)

    X[0] = x0
    E[0] = e0
    RHO[0] = np.array([0.1, 0.1, 0.1], dtype=float)
    ETA[0] = eta_init if "dynamic_et" in actuation else 0.0

    if solver == "pece":
        b_w, a_mid_ode, c_scale_ode = pece_weights(alpha, dt, N)
        FX = np.zeros((N + 1, 3), dtype=float)
    elif solver == "gl":
        w_gl = gl_binomial_weights(alpha, N + 1)
        w_tail = w_gl[1:]
        h_alpha = dt ** alpha
        DX = np.zeros((N + 1, 3), dtype=float)
    else:
        raise ValueError(f"Unknown solver: {solver}")

    beta_int = 1.0 - alpha
    a_mid_rl, c_scale_rl = rl_integral_trapezoidal_weights(beta_int, dt, N)
    int_e = np.zeros(3, dtype=float)
    u_hold = np.zeros(3, dtype=float)
    trigger_steps = []

    def ideal_eq_u(en: np.ndarray, sn: np.ndarray, rhon: np.ndarray) -> np.ndarray:
        sat_s = np.clip(sn / delta_sat, -1.0, 1.0)
        # Exact cancellation of nonlinear & linear drift around E+
        u1 = -(en[2] + (1.0 / c) * en[0] + x_star * en[1] + en[0] * en[1]) - lam_v[0] * en[0] - (rhon[0] + kap_v[0]) * sat_s[0] - eta_v[0] * sn[0]
        if actuation == "single_u1_dynamic_et":
            return np.array([u1, 0.0, 0.0], dtype=float)
        u2 = -(-2.0 * x_star * en[0] - b * en[1] - en[0] * en[0]) - lam_v[1] * en[1] - (rhon[1] + kap_v[1]) * sat_s[1] - eta_v[1] * sn[1]
        u3 = -(-en[0] - c * en[2]) - lam_v[2] * en[2] - (rhon[2] + kap_v[2]) * sat_s[2] - eta_v[2] * sn[2]
        return np.array([u1, u2, u3], dtype=float)

    for n in range(N + 1):
        ti = t[n]
        xn = X[n]
        en = xn - E_plus
        E[n] = en
        E_SHIFT[n] = en - e0
        if n > 0:
            int_e = int_e + 0.5 * dt * (E[n - 1] + E[n])
        rl_int = eval_rl_integral_trap(E_SHIFT, n, beta_int, a_mid_rl, c_scale_rl)
        sn = rl_int + lam_v * int_e
        S[n] = sn

        if actuation == "uncontrolled":
            u_hold = np.zeros(3, dtype=float)
        elif actuation == "single_u1_linear":
            # Tuned linear interest-rate-only Taylor/state rule around E+
            u1_lin = -5.0 * en[0] - x_star * en[1] - 1.5 * en[2]
            u_hold = np.array([u1_lin, 0.0, 0.0], dtype=float)
            trigger_steps.append(n)
        elif actuation in ("full_3ch_dynamic_et", "single_u1_dynamic_et"):
            u_star_n = ideal_eq_u(en, sn, RHO[n])
            s_act = sn if actuation == "full_3ch_dynamic_et" else np.array([sn[0], 0.0, 0.0])
            if n == 0:
                u_hold = u_star_n.copy()
                trigger_steps.append(0)
            else:
                eu_n = float(np.linalg.norm(u_hold - u_star_n))
                lhs = theta_dyn * (eu_n ** 2 - (sigma_u ** 2) * float(np.dot(s_act, s_act)) - delta_u ** 2)
                if lhs >= ETA[n]:
                    u_hold = u_star_n.copy()
                    trigger_steps.append(n)
        else:
            raise ValueError(f"Unknown actuation: {actuation}")

        U[n] = u_hold
        if n == N:
            break

        if actuation in ("full_3ch_dynamic_et", "single_u1_dynamic_et"):
            s_act = sn if actuation == "full_3ch_dynamic_et" else np.array([sn[0], 0.0, 0.0])
            eu_post = float(np.linalg.norm(u_hold - ideal_eq_u(en, sn, RHO[n])))
            RHO[n + 1] = RHO[n] + dt * (gam_v * np.abs(s_act) - mu_v * RHO[n])
            deta = -beta_aux * ETA[n] + (1.0 / (2.0 * sigma_u)) * (
                (sigma_u ** 2) * float(np.dot(s_act, s_act)) + delta_u ** 2 - eu_post ** 2
            )
            ETA[n + 1] = ETA[n] + dt * deta

        dn = disturb_fn(ti)
        fx_n = financial_nominal_rhs(xn, a, b, c) + dn + u_hold
        if solver == "pece":
            FX[n] = fx_n
            x_pred = x0 + b_w[n::-1] @ FX[: n + 1]
            fx_pred = financial_nominal_rhs(x_pred, a, b, c) + disturb_fn(t[n + 1]) + u_hold
            a0 = c_scale_ode * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
            hx = a0 * FX[0]
            if n >= 1:
                hx = hx + (a_mid_ode[n - 1 :: -1] @ FX[1 : n + 1])
            X[n + 1] = x0 + hx + c_scale_ode * fx_pred
        else:
            mem_x = w_tail[: n + 1] @ DX[: n + 1][::-1]
            DX[n + 1] = h_alpha * fx_n - mem_x
            X[n + 1] = x0 + DX[n + 1]

    trig_arr = np.asarray(trigger_steps, dtype=int)
    iet = np.diff(trig_arr) * dt if len(trig_arr) >= 2 else np.array([], dtype=float)
    err_norm = np.linalg.norm(E, axis=1)
    u_norm = np.linalg.norm(U, axis=1)
    tail_idx = int(round(0.75 * N))

    return {
        "t": t,
        "E_plus": E_plus,
        "X": X,
        "E": E,
        "U": U,
        "RHO": RHO,
        "ETA": ETA,
        "trigger_times": t[trig_arr] if len(trig_arr) > 0 else np.array([], dtype=float),
        "metrics": {
            "actuation": actuation,
            "solver": solver,
            "E_plus": [round(float(v), 5) for v in E_plus],
            "n_triggers": int(len(trig_arr)),
            "update_saving_pct": round((1.0 - len(trig_arr) / (N + 1)) * 100.0, 3) if actuation != "uncontrolled" else 100.0,
            "min_iet": float(np.min(iet)) if len(iet) > 0 else float("inf"),
            "min_iet_over_dt": float(np.min(iet) / dt) if len(iet) > 0 else float("inf"),
            "tail_rmse_e": float(np.sqrt(np.mean(err_norm[tail_idx:] ** 2))),
            "tail_rmse_x1": float(np.sqrt(np.mean(E[tail_idx:, 0] ** 2))),
            "tail_rmse_x2": float(np.sqrt(np.mean(E[tail_idx:, 1] ** 2))),
            "tail_rmse_x3": float(np.sqrt(np.mean(E[tail_idx:, 2] ** 2))),
            "final_err_norm": float(err_norm[-1]),
            "max_err_norm": float(np.max(err_norm)),
            "cum_control_effort": float(np.sum(u_norm) * dt),
            "min_eta": float(np.min(ETA)),
        },
    }
