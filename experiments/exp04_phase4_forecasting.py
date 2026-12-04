"""Phase 4 (Section 4.4, EXP-P4-03): Strictly Fair 2x2 Out-of-Sample Forecasting Benchmark
with Complete Baseline Suite (RW, AR(1), ARIMA(1,0,1), VAR(1), FVAR, NCM, FNCM).

Statistics: exact Newey-West HAC Harvey-Leybourne-Newbold Diebold-Mariano tests, moving-block bootstrap 95% CIs,
and Holm-Bonferroni multiple-testing adjustment.

Strict anti-leakage protocol:
  - Expanding-window out-of-sample evaluation on BOTH US (N=289) and China (N=118) native quarterly triplets.
  - At every forecast origin t, mean/std standardization and hyperparameter selection (alpha, ridge)
    use STRICTLY training observations 0..t (with an internal holdout tail inside 0..t).
  - Saves every individual forecast origin to results/exp04_phase4_forecasts.npz.
  - Reports ALL 7 models (including negative results) with zero selective omission.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.fractional_solvers import gl_binomial_weights
from src.empirical_diagnostics import diebold_mariano_hln, block_bootstrap_rmse_diff_ci


# ==============================================================================
# Exact Zero-Leakage Univariate & Multivariate Forecasters
# ==============================================================================

def forecast_rw(X_tr: np.ndarray, h_max: int) -> np.ndarray:
    """Random walk: X_{t+h} = X_t."""
    return np.repeat(X_tr[-1:, :], h_max, axis=0)


def forecast_ar1(X_tr: np.ndarray, h_max: int) -> np.ndarray:
    """Componentwise OLS AR(1) iterated h_max steps."""
    d = X_tr.shape[1]
    preds = np.zeros((h_max, d), dtype=float)
    for j in range(d):
        y = X_tr[1:, j]
        X = np.column_stack([np.ones(len(y)), X_tr[:-1, j]])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        c0, phi = float(b[0]), float(np.clip(b[1], -0.995, 0.995))
        cur = float(X_tr[-1, j])
        for h in range(h_max):
            cur = c0 + phi * cur
            preds[h, j] = cur
    return preds


def forecast_arima101(X_tr: np.ndarray, h_max: int) -> np.ndarray:
    """Componentwise ARIMA(1,0,1) = ARMA(1,1) fitted by exact conditional sum-of-squares (CSS)."""
    d = X_tr.shape[1]
    preds = np.zeros((h_max, d), dtype=float)
    for j in range(d):
        y = X_tr[:, j]
        n = len(y)
        mu0 = float(np.mean(y))
        yc = y - mu0

        def css_loss(params):
            phi, theta = params
            if abs(phi) >= 0.995 or abs(theta) >= 0.995:
                return 1e12
            e = np.zeros(n, dtype=float)
            for t in range(1, n):
                e[t] = yc[t] - phi * yc[t - 1] - theta * e[t - 1]
            return float(np.dot(e[1:], e[1:]))

        # Start from OLS AR(1) phi and theta=0.0
        phi_init = float(np.clip(np.dot(yc[:-1], yc[1:]) / max(float(np.dot(yc[:-1], yc[:-1])), 1e-12), -0.95, 0.95))
        res = minimize(css_loss, x0=[phi_init, 0.0], method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-4, "fatol": 1e-4})
        phi, theta = float(np.clip(res.x[0], -0.99, 0.99)), float(np.clip(res.x[1], -0.99, 0.99))
        e = np.zeros(n, dtype=float)
        for t in range(1, n):
            e[t] = yc[t] - phi * yc[t - 1] - theta * e[t - 1]
        cur = float(yc[-1])
        e_last = float(e[-1])
        for h in range(h_max):
            cur = phi * cur + (theta * e_last if h == 0 else 0.0)
            preds[h, j] = mu0 + cur
    return preds


def _design_features(X: np.ndarray, nonlinear: bool) -> np.ndarray:
    """Design matrix for 2x2 factorial ablation: linear [1, x, y, z] vs Ma-Chen quadratic [1, x, y, z, x*y, x^2]."""
    n = len(X)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    if not nonlinear:
        return np.column_stack([np.ones(n), x, y, z])
    return np.column_stack([np.ones(n), x, y, z, x * y, x * x])


def _caputo_gl_diff_matrix(X_tr: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized exact discrete Caputo-GL derivative for n = 1..N-1:
       ^C Delta^alpha X_n = sum_{j=0}^n w_j^(alpha) (X_{n-j} - X_0).
       Notice: for alpha = 1.0, w_0=1, w_1=-1, w_{j>=2}=0 => exact X_n - X_{n-1}.
       For constant X_n == c, ^C Delta^alpha X_n == 0 identically (zero RL initial-value artifact).
    """
    N, d = X_tr.shape
    Xs = X_tr - X_tr[0:1, :]
    Y = np.empty((N - 1, d), dtype=float)
    w_rev = w[:N]
    for j in range(d):
        # Full causal convolution: conv[n] = sum_{k=0}^n w_k * Xs[n - k]
        conv = np.convolve(Xs[:, j], w_rev, mode="full")[:N]
        Y[:, j] = conv[1:]
    return Y


def _fit_and_rollout_caputo_model(
    X_tr: np.ndarray,
    w: np.ndarray,
    Y_cap_full: np.ndarray,
    Phi_full: np.ndarray,
    t_len: int,
    ridge: float,
    nonlinear: bool,
    h_max: int,
) -> np.ndarray:
    """Fit discrete Caputo fractional difference model strictly on X_tr[:t_len] via ridge OLS
       and iterate h_max steps ahead using exact full-memory Caputo rollout.
    """
    d = X_tr.shape[1]
    Phi = Phi_full[: t_len - 1]
    Y_gl = Y_cap_full[: t_len - 1]
    p = Phi.shape[1]
    reg = ridge * np.eye(p, dtype=float)
    reg[0, 0] = 0.0  # Never penalize intercept
    B = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y_gl)

    # Multi-step recursive rollout strictly using predicted states
    x0 = X_tr[0]
    hist_s = np.vstack([X_tr[:t_len] - x0[None, :], np.zeros((h_max, d), dtype=float)])
    for h in range(h_max):
        n_idx = t_len + h
        x_prev = hist_s[n_idx - 1] + x0
        phi_prev = _design_features(x_prev[None, :], nonlinear=nonlinear)[0]
        rhs = phi_prev @ B
        # Exact Caputo-GL step: (X_n - X_0) = rhs - sum_{j=1}^n w_j (X_{n-j} - X_0)
        mem = w[1 : n_idx + 1] @ hist_s[n_idx - 1 :: -1]
        x_next_s = rhs - mem
        # Guard against explosive quadratic blow-up in nonlinear multi-step rollouts (clip state at +/- 10 stds)
        x_next = np.clip(x_next_s + x0, -10.0, 10.0)
        hist_s[n_idx] = x_next - x0
    return hist_s[t_len : t_len + h_max] + x0[None, :]


def select_and_forecast_2x2(
    X_tr: np.ndarray,
    fractional: bool,
    nonlinear: bool,
    h_max: int,
) -> tuple:
    """Strictly causal hyperparameter selection inside X_tr (last 18% of X_tr as internal validation)."""
    alpha_cands = [0.70, 0.80, 0.88, 0.95, 1.00] if fractional else [1.00]
    ridge_cands = [0.05, 0.5, 2.0, 10.0]

    N = len(X_tr)
    n_val = max(6, min(16, int(round(0.18 * N))))
    split = N - n_val
    Phi_full = _design_features(X_tr[:-1], nonlinear=nonlinear)

    best_score = float("inf")
    best_hp = (1.0, 0.5)
    best_w = None
    best_Y = None

    for al in alpha_cands:
        w = gl_binomial_weights(al, N + h_max + 2)
        Y_cap_full = _caputo_gl_diff_matrix(X_tr, w)
        for rg in ridge_cands:
            # Evaluate 1..4-step internal validation MSE strictly inside X_tr!
            errs = []
            for t_v in range(split, N - 1, 2):
                h_v = min(4, N - t_v)
                pr = _fit_and_rollout_caputo_model(X_tr, w, Y_cap_full, Phi_full, t_v, rg, nonlinear, h_v)
                errs.append(float(np.mean((pr - X_tr[t_v : t_v + h_v]) ** 2)))
            sc = float(np.mean(errs)) if errs else float("inf")
            if sc < best_score:
                best_score = sc
                best_hp = (al, rg)
                best_w = w
                best_Y = Y_cap_full

    preds = _fit_and_rollout_caputo_model(X_tr, best_w, best_Y, Phi_full, N, best_hp[1], nonlinear, h_max)
    return preds, {"alpha": best_hp[0], "ridge": best_hp[1]}


def evaluate_economy_forecasts(
    name: str,
    df: pd.DataFrame,
    horizons: list = [1, 2, 4, 8],
    train_frac: float = 0.55,
    seed: int = 20260405,
) -> tuple:
    """Run strictly causal expanding-window out-of-sample evaluation across all 7 models."""
    vals = df.values.astype(float)
    dates = [d.strftime("%Y-%m-%d") for d in df.index]
    N, d = vals.shape
    h_max = max(horizons)
    t_start = max(45, int(round(train_frac * N)))
    t_end = N - 1 - h_max  # inclusive last origin with full h_max realized targets (index t + h_max <= N - 1)

    model_names = ["RW", "AR1", "ARIMA101", "VAR1_IntLin", "FVAR_FracLin", "NCM_IntNonlin", "FNCM_FracNonlin"]
    # Store raw forecasts in ORIGINAL physical units AND standardized z-units (using strictly causal origin mean/std!)
    origins = list(range(t_start, t_end + 1))
    n_orig = len(origins)

    preds_std = {m: {h: np.zeros((n_orig, d)) for h in horizons} for m in model_names}
    actuals_std = {h: np.zeros((n_orig, d)) for h in horizons}
    preds_raw = {m: {h: np.zeros((n_orig, d)) for h in horizons} for m in model_names}
    actuals_raw = {h: np.zeros((n_orig, d)) for h in horizons}
    selected_alphas = {"FVAR_FracLin": [], "FNCM_FracNonlin": []}

    for oi, t in enumerate(origins):
        X_win_raw = vals[: t + 1]  # Strictly 0..t (inclusive)
        mu = np.mean(X_win_raw, axis=0)
        sd = np.std(X_win_raw, axis=0, ddof=1)
        sd = np.where(sd < 1e-12, 1.0, sd)
        X_win = (X_win_raw - mu) / sd

        # Fit all 7 models strictly on X_win
        f_map = {
            "RW": forecast_rw(X_win, h_max),
            "AR1": forecast_ar1(X_win, h_max),
            "ARIMA101": forecast_arima101(X_win, h_max),
        }
        p_var, _ = select_and_forecast_2x2(X_win, fractional=False, nonlinear=False, h_max=h_max)
        p_fvar, hp_fv = select_and_forecast_2x2(X_win, fractional=True, nonlinear=False, h_max=h_max)
        p_ncm, _ = select_and_forecast_2x2(X_win, fractional=False, nonlinear=True, h_max=h_max)
        p_fncm, hp_fn = select_and_forecast_2x2(X_win, fractional=True, nonlinear=True, h_max=h_max)

        f_map["VAR1_IntLin"] = p_var
        f_map["FVAR_FracLin"] = p_fvar
        f_map["NCM_IntNonlin"] = p_ncm
        f_map["FNCM_FracNonlin"] = p_fncm
        selected_alphas["FVAR_FracLin"].append(hp_fv["alpha"])
        selected_alphas["FNCM_FracNonlin"].append(hp_fn["alpha"])

        for h in horizons:
            y_true_raw = vals[t + h]
            y_true_std = (y_true_raw - mu) / sd
            actuals_raw[h][oi] = y_true_raw
            actuals_std[h][oi] = y_true_std
            for m in model_names:
                p_std = f_map[m][h - 1]
                preds_std[m][h][oi] = p_std
                preds_raw[m][h][oi] = p_std * sd + mu

    # Compute full metrics + HLN modified Diebold-Mariano tests + block-bootstrap 95% CIs + Holm-Bonferroni!
    summary = {
        "economy": name,
        "columns": list(df.columns),
        "n_total": int(N),
        "n_origins": int(n_orig),
        "origin_span": [dates[origins[0]], dates[origins[-1]]],
        "mean_selected_alpha_FVAR": round(float(np.mean(selected_alphas["FVAR_FracLin"])), 4),
        "mean_selected_alpha_FNCM": round(float(np.mean(selected_alphas["FNCM_FracNonlin"])), 4),
        "horizons": {},
    }

    save_arrays = {}
    for h in horizons:
        act = actuals_std[h]
        save_arrays[f"{name}_h{h}_actual_std"] = act
        save_arrays[f"{name}_h{h}_actual_raw"] = actuals_raw[h]

        h_metrics = {}
        err_l2_by_model = {}
        for m in model_names:
            pr = preds_std[m][h]
            save_arrays[f"{name}_h{h}_{m}_pred_std"] = pr
            err = pr - act
            # Aggregate standardized RMSE/MAE across all 3 state variables + per-variable raw RMSE
            rmse_agg = math.sqrt(float(np.mean(err ** 2)))
            mae_agg = float(np.mean(np.abs(err)))
            # Flattened Pearson correlation across all 3 standardized components
            corr_agg = float(np.corrcoef(pr.ravel(), act.ravel())[0, 1]) if np.std(pr) > 1e-12 else 0.0
            per_var_rmse_raw = [round(math.sqrt(float(np.mean((preds_raw[m][h][:, j] - actuals_raw[h][:, j]) ** 2))), 4) for j in range(d)]
            # Per-origin root-mean-square error scalar for DM test (exact multivariate quadratic loss = mean_j e_{t,j}^2!)
            err_scalar = np.sqrt(np.mean(err ** 2, axis=1))
            err_l2_by_model[m] = err_scalar
            h_metrics[m] = {
                "rmse_std": round(rmse_agg, 5),
                "mae_std": round(mae_agg, 5),
                "corr_std": round(corr_agg, 4),
                "per_var_rmse_raw": per_var_rmse_raw,
            }

        # Exact HLN Diebold-Mariano tests comparing FNCM vs ALL 6 competitors (negative DM => FNCM better!)
        dm_comparisons = {}
        raw_pvals = []
        comp_names = [m for m in model_names if m != "FNCM_FracNonlin"]
        for bm in comp_names:
            dm = diebold_mariano_hln(err_l2_by_model["FNCM_FracNonlin"], err_l2_by_model[bm], h=h, loss="sq")
            ci_lo, ci_hi = block_bootstrap_rmse_diff_ci(
                err_l2_by_model["FNCM_FracNonlin"], err_l2_by_model[bm], block_len=max(4, h), n_boot=800, seed=seed + h
            )
            dm["rmse_diff_boot_ci95"] = [ci_lo, ci_hi]
            dm_comparisons[f"FNCM_vs_{bm}"] = dm
            raw_pvals.append((f"FNCM_vs_{bm}", dm["p_val"]))

        # Holm-Bonferroni step-down adjustment across the 6 pairwise DM tests at horizon h
        sorted_p = sorted(raw_pvals, key=lambda kv: kv[1])
        m_tests = len(sorted_p)
        running_max = 0.0
        for rank, (k_name, pv) in enumerate(sorted_p):
            adj = min(1.0, pv * (m_tests - rank))
            running_max = max(running_max, adj)
            dm_comparisons[k_name]["p_holm"] = round(running_max, 5)

        # Direct 2x2 factorial contrasts (pure fractional effect & pure nonlinear effect)
        factorial_dm = {}
        for cname, m1, m2 in [
            ("FVAR_vs_VAR1_fractional_effect", "FVAR_FracLin", "VAR1_IntLin"),
            ("NCM_vs_VAR1_nonlinear_effect", "NCM_IntNonlin", "VAR1_IntLin"),
            ("FNCM_vs_FVAR_nonlinear_given_frac", "FNCM_FracNonlin", "FVAR_FracLin"),
            ("FNCM_vs_NCM_fractional_given_nonlin", "FNCM_FracNonlin", "NCM_IntNonlin"),
        ]:
            dmx = diebold_mariano_hln(err_l2_by_model[m1], err_l2_by_model[m2], h=h, loss="sq")
            ci_lo, ci_hi = block_bootstrap_rmse_diff_ci(
                err_l2_by_model[m1], err_l2_by_model[m2], block_len=max(4, h), n_boot=800, seed=seed + 100 + h
            )
            dmx["rmse_diff_boot_ci95"] = [ci_lo, ci_hi]
            factorial_dm[cname] = dmx

        # Identify best (lowest RMSE) model honestly!
        best_model = min(model_names, key=lambda m: h_metrics[m]["rmse_std"])
        summary["horizons"][f"h{h}"] = {
            "best_model_rmse": best_model,
            "models": h_metrics,
            "dm_hln_tests": dm_comparisons,
            "factorial_2x2_dm": factorial_dm,
        }

    return summary, save_arrays


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 4 (SECTION 4.4, EXP-P4-03): STRICTLY FAIR 2x2 FORECASTING BENCHMARK")
    print("=" * 78)

    us_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "us_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    cn_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "cn_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)

    us_core_df = us_q[["fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"]].dropna()
    us_bis_df = us_q[["fedfunds", "bis_priv_credit_gdp_d4", "cpi_yoy_pct"]].dropna()
    cn_bis_df = cn_q[["bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"]].dropna()

    print(f"\n[1/3] Evaluating US Core Real-Investment Triplet (N={len(us_core_df)}, expanding window, all 7 models)...")
    us_sum, us_arr = evaluate_economy_forecasts("US_core", us_core_df, horizons=[1, 2, 4, 8], train_frac=0.55, seed=20260405)

    print(f"\n[2/3] Evaluating US Harmonized BIS-Credit Triplet (N={len(us_bis_df)}, expanding window, all 7 models)...")
    us_bis_sum, us_bis_arr = evaluate_economy_forecasts("US_bis", us_bis_df, horizons=[1, 2, 4, 8], train_frac=0.55, seed=20260455)

    print(f"\n[3/3] Evaluating China Harmonized BIS-Credit Triplet (N={len(cn_bis_df)}, expanding window, all 7 models)...")
    cn_sum, cn_arr = evaluate_economy_forecasts("CN_bis", cn_bis_df, horizons=[1, 2, 4, 8], train_frac=0.55, seed=20260505)

    for label, s in [("US_core", us_sum), ("US_bis", us_bis_sum), ("CN_bis", cn_sum)]:
        print(f"\n=== {label} RESULTS (origins={s['n_origins']}, {s['origin_span'][0]}..{s['origin_span'][1]}, avg alpha FVAR={s['mean_selected_alpha_FVAR']}, FNCM={s['mean_selected_alpha_FNCM']}) ===")
        for hk in ["h1", "h2", "h4", "h8"]:
            hd = s["horizons"][hk]
            print(f"  Horizon {hk} | BEST RMSE = {hd['best_model_rmse']}")
            for m, mv in hd["models"].items():
                print(f"    {m:16s} | RMSE={mv['rmse_std']:.4f} | MAE={mv['mae_std']:.4f} | Corr={mv['corr_std']:+.4f}")
            for dk in ["FNCM_vs_RW", "FNCM_vs_AR1", "FNCM_vs_ARIMA101", "FNCM_vs_VAR1_IntLin", "FNCM_vs_FVAR_FracLin", "FNCM_vs_NCM_IntNonlin"]:
                dv = hd["dm_hln_tests"][dk]
                print(f"      DM-HLN {dk:24s}: stat={dv['dm_hln']:+6.3f}, p={dv['p_val']:.4f}, p_holm={dv['p_holm']:.4f}, CI95={dv['rmse_diff_boot_ci95']}")
            for fk in ["FVAR_vs_VAR1_fractional_effect", "NCM_vs_VAR1_nonlinear_effect"]:
                fv = hd["factorial_2x2_dm"][fk]
                print(f"      2x2    {fk:32s}: stat={fv['dm_hln']:+6.3f}, p={fv['p_val']:.4f}, CI95={fv['rmse_diff_boot_ci95']}")

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P4-03",
        "runtime_seconds": elapsed,
        "US_core": us_sum,
        "US_bis": us_bis_sum,
        "CN_bis": cn_sum,
    }
    json_path = os.path.join(ROOT, "results", "exp04_phase4_forecasting.json")
    npz_path = os.path.join(ROOT, "results", "exp04_phase4_forecasts.npz")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(npz_path, **us_arr, **us_bis_arr, **cn_arr)
    print(f"\nCOMPLETED EXP-P4-03 in {elapsed:.2f}s -> saved {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
