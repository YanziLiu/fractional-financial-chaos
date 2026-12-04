"""Structural economic-correspondence, counterfactual perturbation, and fractional-memory spectral tools (Phase 3).

Provides:
  1. Perturbed fractional financial system integrator (PECE) testing:
       - Asymmetric linear vs symmetric quadratic financing cost (-beta1*gamma_x*x - (1-beta1)*x^2)
       - Missing Phillips-curve coupling (+kappa_PC * (y - y_ref) in dz/dt)
  2. Exogenous impulse-response & nonlinear shock-amplification simulator (comparing linear vs
     R3 stable vs R2b subcritical multistable tipping vs supercritical chaotic regimes).
  3. Fractional scarring / crisis-recovery metrics (half-life t_50, 90% recovery t_90, cumulative loss)
     across alpha in [0.65, 1.00].
  4. Stochastic Caputo linear/nonlinear simulator + exact Geweke-Porter-Hudak (1983) GPH estimator
     and DFA-1 Hurst estimator to directly audit the (alpha vs GPH d_hat) mapping.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np

from src.fractional_solvers import pece_weights


def perturbed_financial_rhs(
    state: np.ndarray,
    a: float,
    b: float,
    c: float,
    beta_lin: float = 0.0,
    gamma_x: float = 1.5492,
    kappa_pc: float = 0.0,
    y_ref: float = 4.0,
    eq_preserving: bool = False,
) -> np.ndarray:
    """Structurally perturbed 3D financial system testing Ma-Chen assumptions against macro theory.

    - beta_lin in [0, 1] (eq_preserving=False): replaces symmetric -x^2 with -(1-beta_lin)*x^2 - beta_lin*gamma_x*x
      (default gamma_x = 2*x* matches local slope at E_+).
    - beta_lin in [0, 1] (eq_preserving=True): replaces -x^2 with -(1-beta_lin)*x^2 - beta_lin*(2*x_* * x - x_*^2),
      preserving BOTH the exact equilibrium E_+ AND the local derivative g'_beta(x_*) = -2*x_* identically!
    - kappa_pc >= 0: introduces missing Phillips-curve demand-pull inflation (+kappa_pc*(y - y_ref)) in z-eq.
    """
    x, y, z = state
    dx = z + (y - a) * x
    if eq_preserving:
        x_star = 0.5 * gamma_x
        fin_term = -(1.0 - beta_lin) * (x * x) - beta_lin * (gamma_x * x - x_star * x_star)
    else:
        fin_term = -(1.0 - beta_lin) * (x * x) - beta_lin * gamma_x * x
    dy = 1.0 - b * y + fin_term
    dz = -x - c * z + kappa_pc * (y - y_ref)
    return np.array([dx, dy, dz], dtype=float)


def simulate_perturbed_pece(
    a: float,
    b: float,
    c: float,
    alpha: float,
    x0: np.ndarray,
    dt: float,
    t_final: float,
    beta_lin: float = 0.0,
    gamma_x: float = 1.5492,
    kappa_pc: float = 0.0,
    y_ref: float = 4.0,
    forcing: Optional[np.ndarray] = None,
    blowup_radius: float = 1e4,
    eq_preserving: bool = False,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """PECE integration of the structurally perturbed (and optionally forced) fractional financial system."""
    N = int(round(t_final / dt))
    t = np.arange(N + 1, dtype=float) * dt
    X = np.zeros((N + 1, 3), dtype=float)
    X[0] = np.asarray(x0, dtype=float)
    has_f = forcing is not None

    if abs(alpha - 1.0) < 1e-12:
        for n in range(N):
            xn = X[n]
            fn = forcing[n] if has_f else 0.0
            k1 = perturbed_financial_rhs(xn, a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn
            k2 = perturbed_financial_rhs(xn + 0.5 * dt * k1, a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn
            k3 = perturbed_financial_rhs(xn + 0.5 * dt * k2, a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn
            k4 = perturbed_financial_rhs(xn + dt * k3, a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn
            xn1 = xn + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(xn1)) or float(np.dot(xn1, xn1)) > blowup_radius * blowup_radius:
                return t[: n + 1], X[: n + 1], False
            X[n + 1] = xn1
        return t, X, True

    b_w, a_mid, c_scale = pece_weights(alpha, dt, N)
    F = np.zeros((N + 1, 3), dtype=float)
    x0_arr = X[0].copy()
    for n in range(N):
        fn = forcing[n] if has_f else 0.0
        fn1 = forcing[min(n + 1, N)] if has_f else 0.0
        F[n] = perturbed_financial_rhs(X[n], a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn
        x_pred = x0_arr + b_w[n::-1] @ F[: n + 1]
        fx_pred = perturbed_financial_rhs(x_pred, a, b, c, beta_lin, gamma_x, kappa_pc, y_ref, eq_preserving) + fn1
        a0 = c_scale * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
        hist = a0 * F[0]
        if n >= 1:
            hist = hist + (a_mid[n - 1 :: -1] @ F[1 : n + 1])
        xn1 = x0_arr + hist + c_scale * fx_pred
        if not np.all(np.isfinite(xn1)) or float(np.dot(xn1, xn1)) > blowup_radius * blowup_radius:
            return t[: n + 1], X[: n + 1], False
        X[n + 1] = xn1
    return t, X, True


def simulate_scalar_caputo_forced(
    alpha: float,
    lam: float,
    xi: np.ndarray,
    dt: float,
    u0: float = 0.0,
) -> np.ndarray:
    """Integrate scalar linear Caputo equation _0^C D_t^alpha u(t) + lam * u(t) = xi(t) via PECE.

    When lam = 0: pure fractional integrator (PSD ~ omega^(-2*alpha) => GPH d ~ alpha).
    When lam > 0: damped fractional Langevin/relaxation (PSD = |(i*omega)^alpha + lam|^(-2),
                  flat as omega -> 0 => low-frequency GPH d -> 0, NOT alpha and NOT 1-alpha!).
    """
    N = len(xi) - 1
    u = np.zeros(N + 1, dtype=float)
    u[0] = u0
    if abs(alpha - 1.0) < 1e-12:
        for n in range(N):
            # Trapezoidal / Crank-Nicolson for exact stability
            u[n + 1] = (u[n] * (1.0 - 0.5 * dt * lam) + 0.5 * dt * (xi[n] + xi[n + 1])) / (1.0 + 0.5 * dt * lam)
        return u

    b_w, a_mid, c_scale = pece_weights(alpha, dt, N)
    F = np.zeros(N + 1, dtype=float)
    for n in range(N):
        F[n] = -lam * u[n] + xi[n]
        u_pred = u0 + float(b_w[n::-1] @ F[: n + 1])
        f_pred = -lam * u_pred + xi[n + 1]
        a0 = c_scale * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
        hist = a0 * F[0]
        if n >= 1:
            hist += float(a_mid[n - 1 :: -1] @ F[1 : n + 1])
        u[n + 1] = u0 + hist + c_scale * f_pred
    return u


def gph_estimate(series: np.ndarray, power: float = 0.55) -> Dict[str, float]:
    """Exact Geweke & Porter-Hudak (1983, JTSA) log-periodogram fractional integration estimator d_hat.

    Regresses log(I(omega_j)) on -2*log(2*sin(omega_j / 2)) for j = 1, ..., m = floor(n^power).
    """
    x = np.asarray(series, dtype=float)
    x = x - np.mean(x)
    n = len(x)
    if n < 32 or np.std(x) < 1e-12:
        return {"d_hat": float("nan"), "se_asy": float("nan"), "m": 0}
    m = max(6, min(n // 2 - 1, int(math.floor(n ** power))))
    fft_vals = np.fft.rfft(x)
    # Periodogram I(omega_j) = |FFT_j|^2 / (2*pi*n) for j = 1..m
    periodogram = (np.abs(fft_vals[1 : m + 1]) ** 2) / (2.0 * math.pi * n)
    periodogram = np.maximum(periodogram, 1e-300)
    freqs = 2.0 * math.pi * np.arange(1, m + 1, dtype=float) / n
    reg_x = -2.0 * np.log(2.0 * np.sin(0.5 * freqs))
    reg_y = np.log(periodogram)
    xm = np.mean(reg_x)
    ym = np.mean(reg_y)
    sxx = float(np.sum((reg_x - xm) ** 2))
    d_hat = float(np.sum((reg_x - xm) * (reg_y - ym)) / sxx)
    se_asy = math.sqrt((math.pi ** 2 / 6.0) / sxx)
    return {"d_hat": round(d_hat, 4), "se_asy": round(se_asy, 4), "m": int(m)}


def dfa_hurst(series: np.ndarray, min_box: int = 8, max_box: Optional[int] = None) -> float:
    """First-order Detrended Fluctuation Analysis (DFA-1) scaling exponent H_DFA.

    Note: for stationary fGn, H_DFA in (0, 1); for integrated fBm / random walk, H_DFA in (1, 2).
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 64 or np.std(x) < 1e-12:
        return float("nan")
    y = np.cumsum(x - np.mean(x))
    if max_box is None:
        max_box = max(min_box * 2, n // 4)
    sizes = np.unique(np.round(np.geomspace(min_box, max_box, 14)).astype(int))
    sizes = sizes[(sizes >= 4) & (sizes <= n // 2)]
    flucts = []
    valid_s = []
    for s in sizes:
        n_seg = n // s
        if n_seg < 2:
            continue
        t_idx = np.arange(s, dtype=float)
        t_c = t_idx - np.mean(t_idx)
        t_var = float(np.dot(t_c, t_c))
        rms_list = []
        for k in range(n_seg):
            seg = y[k * s : (k + 1) * s]
            slope = float(np.dot(t_c, seg - np.mean(seg)) / t_var)
            intercept = float(np.mean(seg) - slope * np.mean(t_idx))
            resid = seg - (slope * t_idx + intercept)
            rms_list.append(float(np.mean(resid * resid)))
        f_s = math.sqrt(float(np.mean(rms_list)))
        if f_s > 1e-15:
            valid_s.append(float(s))
            flucts.append(f_s)
    if len(valid_s) < 3:
        return float("nan")
    return round(float(np.polyfit(np.log(valid_s), np.log(flucts), 1)[0]), 4)
