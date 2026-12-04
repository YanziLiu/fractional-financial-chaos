"""Verified full-history Caputo fractional ODE solvers and RL fractional quadrature.

Provides two independent numerical schemes for cross-verification:
  1. Diethelm-Ford-Freed Adams-Bashforth-Moulton Predictor-Corrector (PECE).
  2. Shifted Grunwald-Letnikov (GL) explicit scheme.

Also provides exact analytical benchmarks (Mittag-Leffler linear decay & power-law forcing)
evaluated via mpmath for solver verification prior to any dynamical or control claims.
"""

from __future__ import annotations

import math
from typing import Callable, Tuple

import mpmath
import numpy as np
from scipy.special import gamma


def mittag_leffler_e(alpha: float, beta: float, z_arr: np.ndarray) -> np.ndarray:
    """High-precision Mittag-Leffler function E_{alpha, beta}(z) via mpmath power series."""
    out = np.zeros_like(z_arr, dtype=float)
    mpmath.mp.dps = 30
    for idx, z in np.ndenumerate(z_arr):
        z_mp = mpmath.mpf(float(z))
        # Direct power series is globally convergent; use nsum or truncated sum for |z| moderate
        # For large negative z, mpmath.hyper/direct sum with high dps converges accurately up to |z|~25
        s = mpmath.mpf(0)
        term = mpmath.mpf(1) / mpmath.gamma(beta)
        s += term
        k = 1
        while k < 400:
            term = (z_mp ** k) / mpmath.gamma(alpha * k + beta)
            s += term
            if abs(term) < mpmath.mpf("1e-26") * (1 + abs(s)):
                break
            k += 1
        out[idx] = float(s)
    return out


def gl_binomial_weights(alpha: float, n_max: int) -> np.ndarray:
    """Grunwald-Letnikov binomial weights w_0 = 1, w_k = (1 - (alpha + 1)/k) * w_{k-1}."""
    w = np.zeros(n_max + 1, dtype=float)
    w[0] = 1.0
    for k in range(1, n_max + 1):
        w[k] = (1.0 - (alpha + 1.0) / k) * w[k - 1]
    return w


def pece_weights(alpha: float, dt: float, n_steps: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Precompute Diethelm-Ford-Freed PECE predictor (b) and corrector (a_mid) weights."""
    k = np.arange(0, n_steps + 2, dtype=float)
    b_w = (dt ** alpha / gamma(alpha + 1.0)) * ((k[1:] ** alpha) - (k[:-1] ** alpha))
    c_scale = (dt ** alpha) / gamma(alpha + 2.0)
    j = np.arange(1, n_steps + 1, dtype=float)
    a_mid = c_scale * (
        (j + 1.0) ** (alpha + 1.0) - 2.0 * (j ** (alpha + 1.0)) + (j - 1.0) ** (alpha + 1.0)
    )
    return b_w, a_mid, c_scale


def rl_integral_trapezoidal_weights(order_beta: float, dt: float, n_steps: int) -> Tuple[np.ndarray, float]:
    """Product-trapezoidal weights for Riemann-Liouville fractional integral _0 I_t^{beta} g(t).

    For g(t_0) = 0, yields O(dt^2) accuracy for smooth g and exact integration for linear g.
    """
    c_scale = (dt ** order_beta) / gamma(order_beta + 2.0)
    j = np.arange(1, n_steps + 1, dtype=float)
    a_mid = c_scale * (
        (j + 1.0) ** (order_beta + 1.0)
        - 2.0 * (j ** (order_beta + 1.0))
        + (j - 1.0) ** (order_beta + 1.0)
    )
    return a_mid, c_scale


def eval_rl_integral_trap(
    g_hist: np.ndarray,
    n: int,
    order_beta: float,
    a_mid: np.ndarray,
    c_scale: float,
) -> np.ndarray:
    """Evaluate _0 I_{t_n}^{beta} g(t) using product-trapezoidal quadrature at step n."""
    if n == 0:
        return np.zeros_like(g_hist[0], dtype=float)
    a0 = c_scale * ((n - 1) ** (order_beta + 1.0) - (n - 1 - order_beta) * (n ** order_beta))
    val = a0 * g_hist[0] + c_scale * g_hist[n]
    if n >= 2:
        val = val + (a_mid[n - 2 :: -1] @ g_hist[1:n])
    return val


def solve_caputo_pece_general(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    alpha: float,
    dt: float,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve _0^C D_t^alpha z(t) = rhs(t, z(t)) via full-history Adams-Bashforth-Moulton PECE."""
    z0 = np.asarray(z0, dtype=float)
    dim = z0.shape[0]
    t = np.arange(n_steps + 1, dtype=float) * dt
    Z = np.zeros((n_steps + 1, dim), dtype=float)
    F = np.zeros((n_steps + 1, dim), dtype=float)
    Z[0] = z0
    F[0] = rhs(0.0, z0)
    b_w, a_mid, c_scale = pece_weights(alpha, dt, n_steps)

    for n in range(n_steps):
        z_pred = z0 + b_w[n::-1] @ F[: n + 1]
        f_pred = rhs(t[n + 1], z_pred)
        a0 = c_scale * ((n ** (alpha + 1.0)) - (n - alpha) * ((n + 1.0) ** alpha))
        hist = a0 * F[0]
        if n >= 1:
            hist = hist + (a_mid[n - 1 :: -1] @ F[1 : n + 1])
        Z[n + 1] = z0 + hist + c_scale * f_pred
        F[n + 1] = rhs(t[n + 1], Z[n + 1])
    return t, Z


def solve_caputo_gl_general(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    z0: np.ndarray,
    alpha: float,
    dt: float,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve _0^C D_t^alpha z(t) = rhs(t, z(t)) via explicit full-history Grunwald-Letnikov."""
    z0 = np.asarray(z0, dtype=float)
    dim = z0.shape[0]
    t = np.arange(n_steps + 1, dtype=float) * dt
    Z = np.zeros((n_steps + 1, dim), dtype=float)
    DZ = np.zeros((n_steps + 1, dim), dtype=float)
    Z[0] = z0
    w_gl = gl_binomial_weights(alpha, n_steps + 1)
    w_tail = w_gl[1:]
    h_alpha = dt ** alpha

    for n in range(n_steps):
        fn = rhs(t[n], Z[n])
        mem = w_tail[: n + 1] @ DZ[: n + 1][::-1]
        DZ[n + 1] = h_alpha * fn - mem
        Z[n + 1] = z0 + DZ[n + 1]
    return t, Z


def benchmark_solvers(alpha: float = 0.85, lam: float = 1.2, t_final: float = 4.0) -> dict:
    """Verify PECE, GL, and product-trapezoidal RL integral against exact analytical benchmarks."""
    dts = [0.04, 0.02, 0.01, 0.005]
    results = {"alpha": alpha, "lam": lam, "t_final": t_final, "mittag_leffler": [], "rl_integral": []}

    # Benchmark 1: _0^C D_t^alpha z = -lam * z, z(0)=1.5 -> exact z(t) = 1.5 * E_{alpha, 1}(-lam * t^alpha)
    z0_val = 1.5
    for dt in dts:
        n_steps = int(round(t_final / dt))
        t_p, z_p = solve_caputo_pece_general(lambda ti, z: -lam * z, np.array([z0_val]), alpha, dt, n_steps)
        t_g, z_g = solve_caputo_gl_general(lambda ti, z: -lam * z, np.array([z0_val]), alpha, dt, n_steps)
        # Evaluate exact solution on coarse shared checkpoints (every 0.2s) for speed & exactness
        stride = max(1, int(round(0.2 / dt)))
        idx = np.arange(0, n_steps + 1, stride)
        z_exact = z0_val * mittag_leffler_e(alpha, 1.0, -lam * (t_p[idx] ** alpha))
        err_pece = float(np.max(np.abs(z_p[idx, 0] - z_exact)))
        err_gl = float(np.max(np.abs(z_g[idx, 0] - z_exact)))
        results["mittag_leffler"].append(
            {"dt": dt, "n_steps": n_steps, "linf_err_pece": err_pece, "linf_err_gl": err_gl}
        )

    # Empirical convergence orders
    for key in ["linf_err_pece", "linf_err_gl"]:
        errs = [row[key] for row in results["mittag_leffler"]]
        orders = [math.log(errs[i] / errs[i + 1], 2.0) for i in range(len(errs) - 1)]
        results[f"empirical_orders_{key}"] = [round(o, 3) for o in orders]

    # Benchmark 2: RL integral _0 I_t^{1-alpha} (t^nu) = Gamma(nu+1)/Gamma(nu+2-alpha) * t^{nu+1-alpha}
    nu = 2.0
    beta_int = 1.0 - alpha
    coeff = gamma(nu + 1.0) / gamma(nu + 1.0 + beta_int)
    for dt in dts:
        n_steps = int(round(t_final / dt))
        t = np.arange(n_steps + 1, dtype=float) * dt
        g_hist = (t ** nu)[:, None]
        a_mid, c_scale = rl_integral_trapezoidal_weights(beta_int, dt, n_steps)
        num_vals = np.array([eval_rl_integral_trap(g_hist, n, beta_int, a_mid, c_scale)[0] for n in range(n_steps + 1)])
        exact_vals = coeff * (t ** (nu + beta_int))
        err_rl = float(np.max(np.abs(num_vals - exact_vals)))
        results["rl_integral"].append({"dt": dt, "linf_err_rl_trap": err_rl})

    rl_errs = [r["linf_err_rl_trap"] for r in results["rl_integral"]]
    results["empirical_orders_rl_trap"] = [round(math.log(rl_errs[i] / rl_errs[i + 1], 2.0), 3) for i in range(len(rl_errs) - 1)]
    return results
