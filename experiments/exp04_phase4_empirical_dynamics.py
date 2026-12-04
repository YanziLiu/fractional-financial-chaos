"""Phase 4 (Section 4.3, EXP-P4-02): Empirical Dynamical Diagnostics & Discriminatory Power Audit.

Executes:
  [Part A] Finite-sample discriminatory power control benchmark across 5 known synthetic generators
           (AR1, GARCH11, ARFIMA d=0.35, 2-State Markov-Switching, True Caputo Chaos) at N=160.
  [Part B] Full empirical dynamical battery on harmonized native quarterly US (N=289/287) &
           China (N=118/154) series: multi-bandwidth GPH, DFA-1, ADF, KPSS, Andrews Sup-F break,
           AR-prewhitened BDS (m=2,3) with 199 IAAFT surrogates, fixed-RR RQA (DET/LAM/Lmax)
           with 199 IAAFT surrogates, and Rosenstein finite-sample divergence.
  [Part C] Historical era comparisons (US: Great Inflation vs Great Moderation vs Post-2008;
           China: Pre-2008 vs Post-2008) testing Diebold-Inoue break confounding of long memory.
  [Part D] Nonlinear saving-volatility & saving x persistence interaction regressions with exact
           Newey-West HAC standard errors on harmonized World Bank WDI annual US & China panels
           (directly testing Mechanism 8's falsification red line; ZERO quarterly interpolation!).
"""

from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.economic_correspondence import gph_estimate, dfa_hurst
from src.empirical_diagnostics import (
    bds_test,
    ar_prewhiten,
    iaaft_surrogates,
    rqa_metrics,
    rosenstein_divergence,
    adf_test,
    kpss_test,
    sup_f_break_test,
    newey_west_ols,
    generate_synthetic_controls,
)


def full_series_diagnostic(
    series: np.ndarray,
    dates: list = None,
    n_surr: int = 199,
    seed: int = 20260404,
) -> dict:
    """Run complete non-cheating dynamical & econometric diagnostic battery on a 1D series."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    # 1. Long memory (multi-bandwidth GPH + DFA-1; NEVER mapped to Caputo alpha!)
    g50 = gph_estimate(x, 0.50)
    g55 = gph_estimate(x, 0.55)
    g65 = gph_estimate(x, 0.65)
    h_dfa = dfa_hurst(x)

    # 2. Unit root & structural break
    adf = adf_test(x)
    kpss = kpss_test(x)
    supf = sup_f_break_test(x)
    break_date = dates[supf["break_index"]] if (dates is not None and 0 <= supf["break_index"] < len(dates)) else None

    # 3. AR-prewhitened BDS (m=2, 3) + 199 IAAFT surrogates
    resid, ar_p = ar_prewhiten(x, max_lag=4)
    bds2 = bds_test(resid, m=2, eps_mult=0.7)
    bds3 = bds_test(resid, m=3, eps_mult=0.7)

    # Generate 199 IAAFT surrogates of the raw series x (preserving exact spectrum & marginal distribution)
    surrs = iaaft_surrogates(x, n_surr=n_surr, max_iter=80, seed=seed)
    surr_bds2 = np.empty(n_surr, dtype=float)
    surr_det = np.empty(n_surr, dtype=float)
    surr_ros = np.empty(n_surr, dtype=float)

    # Observed RQA (fixed RR=10%) and Rosenstein slope on raw standardized series
    rqa_obs = rqa_metrics(x, dim=3, tau=1, target_rr=0.10)
    ros_obs = rosenstein_divergence(x, dim=3, tau=1, theiler=4, fit_steps=6)

    for b in range(n_surr):
        sb = surrs[b]
        r_sb, _ = ar_prewhiten(sb, max_lag=ar_p)
        surr_bds2[b] = bds_test(r_sb, m=2, eps_mult=0.7)["bds_stat"]
        surr_det[b] = rqa_metrics(sb, dim=3, tau=1, target_rr=0.10)["det"]
        surr_ros[b] = rosenstein_divergence(sb, dim=3, tau=1, theiler=4, fit_steps=6)

    p_iaaft_bds2 = float((1 + np.sum(np.abs(surr_bds2) >= abs(bds2["bds_stat"]))) / (n_surr + 1))
    p_iaaft_det = float((1 + np.sum(surr_det >= rqa_obs["det"])) / (n_surr + 1))
    p_iaaft_ros = float((1 + np.sum(surr_ros >= ros_obs)) / (n_surr + 1))

    return {
        "n_obs": int(n),
        "std": round(float(np.std(x, ddof=1)), 4),
        "gph_d_p50": g50["d_hat"],
        "gph_d_p55": g55["d_hat"],
        "gph_se_p55": g55["se_asy"],
        "gph_d_p65": g65["d_hat"],
        "dfa_h": h_dfa,
        "adf_stat": adf["adf_stat"],
        "adf_reject_ur_5pct": adf["reject_unit_root_5pct"],
        "kpss_stat": kpss["kpss_stat"],
        "kpss_reject_stat_5pct": kpss["reject_stationarity_5pct"],
        "sup_wald": supf["sup_wald"],
        "break_detected_5pct": supf["break_detected_5pct"],
        "break_date": break_date,
        "ar_prewhiten_lag": ar_p,
        "bds2_stat": bds2["bds_stat"],
        "bds2_p_asy": bds2["p_val_asy"],
        "bds2_p_iaaft": round(p_iaaft_bds2, 4),
        "bds3_stat": bds3["bds_stat"],
        "bds3_p_asy": bds3["p_val_asy"],
        "rqa_det": rqa_obs["det"],
        "rqa_det_surr_mean": round(float(np.mean(surr_det)), 4),
        "rqa_det_p_iaaft": round(p_iaaft_det, 4),
        "rqa_lam": rqa_obs["lam"],
        "rqa_lmax": rqa_obs["l_max"],
        "rosenstein_slope": ros_obs,
        "rosenstein_surr_mean": round(float(np.nanmean(surr_ros)), 5),
        "rosenstein_p_iaaft": round(p_iaaft_ros, 4),
    }


def run_era_comparisons(us_q: pd.DataFrame, cn_q: pd.DataFrame) -> dict:
    """Compare dynamics across historical macroeconomic eras (checking Diebold-Inoue break effects)."""
    eras = {
        "US_GreatInflation_1955_1983": (us_q.loc["1955-01-01":"1983-12-31"], ["fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"]),
        "US_GreatModeration_1984_2007": (us_q.loc["1984-01-01":"2007-12-31"], ["fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"]),
        "US_PostGFC_2008_2026": (us_q.loc["2008-01-01":"2026-12-31"], ["fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"]),
        "CN_PreGFC_1996_2007": (cn_q.loc["1996-01-01":"2007-12-31"], ["bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"]),
        "CN_PostGFC_2008_2025": (cn_q.loc["2008-01-01":"2025-12-31"], ["bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"]),
    }
    out = {}
    for ename, (df, cols) in eras.items():
        er = {}
        for col in cols:
            s = df[col].dropna().values
            if len(s) < 25:
                continue
            r_ar, p_ar = ar_prewhiten(s, max_lag=2)
            g55 = gph_estimate(s, 0.55)
            b2 = bds_test(r_ar, m=2, eps_mult=0.7)
            rq = rqa_metrics(s, dim=3, tau=1, target_rr=0.10)
            ac1 = float(np.corrcoef(s[:-1], s[1:])[0, 1]) if len(s) > 3 else float("nan")
            er[col] = {
                "n": int(len(s)),
                "mean": round(float(np.mean(s)), 3),
                "std": round(float(np.std(s, ddof=1)), 3),
                "ar1_corr": round(ac1, 4),
                "gph_d_p55": g55["d_hat"],
                "bds2_stat": b2["bds_stat"],
                "bds2_p_asy": b2["p_val_asy"],
                "rqa_det": rq["det"],
            }
        out[ename] = er
    return out


def run_saving_volatility_hac_audit(ann_df: pd.DataFrame) -> dict:
    """Test Mechanism 8's falsification criterion: nonlinear saving-volatility & saving x memory interaction
    on harmonized World Bank WDI annual US & China panels with exact Newey-West HAC inference.
    ZERO quarterly interpolation!
    """
    out = {}
    pooled_rows = []
    for iso in ["USA", "CHN"]:
        sub = ann_df[ann_df["country"] == iso].sort_values("year").copy()
        # Require saving (% GDP), CPI inflation (%), real GDP growth (%)
        sub = sub[["year", "NY.GNS.ICTR.ZS", "NE.GDI.FTOT.ZS", "FP.CPI.TOTL.ZG", "NY.GDP.MKTP.KD.ZG"]].dropna().reset_index(drop=True)
        # Strictly causal 5-year rolling macro volatility (std of GDP growth + CPI inflation, standardized within country)
        # paired with 1-year lagged saving rate S_{t-1} and 5-year causal AR(1) persistence of inflation!
        win = 5
        rows = []
        for i in range(win, len(sub)):
            w_gdp = sub["NY.GDP.MKTP.KD.ZG"].iloc[i - win + 1 : i + 1].values
            w_cpi = sub["FP.CPI.TOTL.ZG"].iloc[i - win + 1 : i + 1].values
            w_inv = sub["NE.GDI.FTOT.ZS"].iloc[i - win + 1 : i + 1].values
            vol_gdp = float(np.std(w_gdp, ddof=1))
            vol_cpi = float(np.std(w_cpi, ddof=1))
            vol_inv = float(np.std(w_inv, ddof=1))
            # Causal 5-year persistence proxy (lag-1 autocorrelation of CPI over preceding 6 years if available)
            if i >= win + 1:
                seg = sub["FP.CPI.TOTL.ZG"].iloc[i - win : i + 1].values
                pers = float(np.corrcoef(seg[:-1], seg[1:])[0, 1]) if np.std(seg[:-1]) > 1e-8 and np.std(seg[1:]) > 1e-8 else 0.0
            else:
                pers = np.nan
            rows.append({
                "year": int(sub["year"].iloc[i]),
                "country": iso,
                "saving_lag1": float(sub["NY.GNS.ICTR.ZS"].iloc[i - 1]),
                "vol_gdp_5y": vol_gdp,
                "vol_cpi_5y": vol_cpi,
                "vol_inv_5y": vol_inv,
                "cpi_pers_lag": pers,
            })
        rdf = pd.DataFrame(rows).dropna()
        pooled_rows.append(rdf)

        # Standardize saving for numerical conditioning in quadratic & interaction terms
        S = rdf["saving_lag1"].values
        Sc = S - np.mean(S)
        P = rdf["cpi_pers_lag"].values
        Pc = P - np.mean(P)

        ctry_res = {"n_obs": int(len(rdf)), "year_span": [int(rdf["year"].min()), int(rdf["year"].max())], "saving_mean": round(float(np.mean(S)), 2), "saving_std": round(float(np.std(S, ddof=1)), 2)}
        for target in ["vol_gdp_5y", "vol_cpi_5y"]:
            y = rdf[target].values
            # Model 1: Linear saving
            m_lin = newey_west_ols(np.column_stack([np.ones(len(y)), Sc]), y, lags=4)
            # Model 2: Quadratic saving (tests non-monotonic / inverted-U re-entrance!)
            m_quad = newey_west_ols(np.column_stack([np.ones(len(y)), Sc, Sc ** 2]), y, lags=4)
            # Model 3: Saving x persistence interaction
            m_int = newey_west_ols(np.column_stack([np.ones(len(y)), Sc, Pc, Sc * Pc]), y, lags=4)
            ctry_res[target] = {
                "linear_beta_S": round(float(m_lin["beta"][1]), 4),
                "linear_p_hac": round(float(m_lin["p_hac"][1]), 4),
                "linear_r2": m_lin["r2"],
                "quad_beta_S": round(float(m_quad["beta"][1]), 4),
                "quad_beta_S2": round(float(m_quad["beta"][2]), 5),
                "quad_p_hac_S2": round(float(m_quad["p_hac"][2]), 4),
                "quad_r2": m_quad["r2"],
                "inter_beta_SxP": round(float(m_int["beta"][3]), 4),
                "inter_p_hac_SxP": round(float(m_int["p_hac"][3]), 4),
                "inter_r2": m_int["r2"],
            }
        out[iso] = ctry_res

    # Pooled US + China with country fixed effect
    pdf = pd.concat(pooled_rows, ignore_index=True)
    S_p = pdf["saving_lag1"].values
    Sc_p = S_p - np.mean(S_p)
    fe_cn = (pdf["country"] == "CHN").astype(float).values
    P_p = pdf["cpi_pers_lag"].values - np.mean(pdf["cpi_pers_lag"].values)
    pool_res = {"n_obs": int(len(pdf))}
    for target in ["vol_gdp_5y", "vol_cpi_5y"]:
        y = pdf[target].values
        mq = newey_west_ols(np.column_stack([np.ones(len(y)), fe_cn, Sc_p, Sc_p ** 2]), y, lags=4)
        mi = newey_west_ols(np.column_stack([np.ones(len(y)), fe_cn, Sc_p, P_p, Sc_p * P_p]), y, lags=4)
        pool_res[target] = {
            "fe_quad_beta_S": round(float(mq["beta"][2]), 4),
            "fe_quad_beta_S2": round(float(mq["beta"][3]), 5),
            "fe_quad_p_hac_S2": round(float(mq["p_hac"][3]), 4),
            "fe_quad_r2": mq["r2"],
            "fe_inter_beta_SxP": round(float(mi["beta"][4]), 4),
            "fe_inter_p_hac_SxP": round(float(mi["p_hac"][4]), 4),
            "fe_inter_r2": mi["r2"],
        }
    out["POOLED_US_CHN_FE"] = pool_res
    return out


def main():
    t0 = time.time()
    print("=" * 78)
    print("PHASE 4 (SECTION 4.3, EXP-P4-02): SYNTHETIC CONTROLS & US/CHINA DYNAMICS")
    print("=" * 78)

    # Part A: 5 known synthetic controls (N=160)
    print("\n[1/4] Benchmarking diagnostic specificity on 5 known synthetic controls (N=160, 199 IAAFT surr)...")
    controls = generate_synthetic_controls(n_obs=160, seed=20260404)
    ctrl_res = {}
    for idx, (cname, arr) in enumerate(controls.items()):
        r = full_series_diagnostic(arr, dates=None, n_surr=199, seed=20260404 + idx * 100)
        ctrl_res[cname] = r
        print(
            f"  {cname:24s} | GPH(p55)={r['gph_d_p55']:+.3f} | DFA={r['dfa_h']:.3f} | "
            f"SupW={r['sup_wald']:5.1f} | BDS2={r['bds2_stat']:+5.2f} (p_IAAFT={r['bds2_p_iaaft']:.3f}) | "
            f"DET={r['rqa_det']:.3f} (p_IAAFT={r['rqa_det_p_iaaft']:.3f}) | Ros={r['rosenstein_slope']:+.4f} (p={r['rosenstein_p_iaaft']:.3f})"
        )

    # Part B: Real official US & China native quarterly series
    print("\n[2/4] Running full IAAFT/BDS/RQA/long-memory battery on official US & China quarterly series...")
    us_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "us_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    cn_q = pd.read_csv(os.path.join(ROOT, "data", "processed", "cn_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    ann_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "us_china_annual_wdi_harmonized.csv"))

    real_specs = [
        ("US_fedfunds", us_q["fedfunds"].dropna()),
        ("US_real_inv_yoy", us_q["real_inv_yoy_pct"].dropna()),
        ("US_cpi_yoy", us_q["cpi_yoy_pct"].dropna()),
        ("US_bis_credit_d4", us_q["bis_priv_credit_gdp_d4"].dropna()),
        ("CN_bis_policy_rate", cn_q["bis_policy_rate_pct"].dropna()),
        ("CN_bis_credit_d4", cn_q["bis_priv_credit_gdp_d4"].dropna()),
        ("CN_cpi_yoy_oecd", cn_q["cpi_yoy_oecd_pct"].dropna()),
    ]
    emp_res = {}
    for idx, (sname, ser) in enumerate(real_specs):
        dts = [d.strftime("%Y-%m-%d") for d in ser.index]
        r = full_series_diagnostic(ser.values, dates=dts, n_surr=199, seed=20260500 + idx * 100)
        r["span"] = [dts[0], dts[-1]]
        emp_res[sname] = r
        print(
            f"  {sname:20s} (N={r['n_obs']:3d}) | GPH55={r['gph_d_p55']:+.3f} | "
            f"Break={r['break_date']} (W={r['sup_wald']:5.1f}) | BDS2={r['bds2_stat']:+5.2f} (p_IAAFT={r['bds2_p_iaaft']:.3f}) | "
            f"DET={r['rqa_det']:.3f} (p_IAAFT={r['rqa_det_p_iaaft']:.3f}) | Ros={r['rosenstein_slope']:+.4f} (p={r['rosenstein_p_iaaft']:.3f})"
        )

    # Part C: Historical eras
    print("\n[3/4] Comparing historical eras (checking Diebold-Inoue break confounding)...")
    era_res = run_era_comparisons(us_q, cn_q)
    for ename, cols_d in era_res.items():
        print(f"  {ename}:")
        for col, vals in cols_d.items():
            print(f"    {col:24s} | n={vals['n']:3d} | std={vals['std']:5.2f} | ar1={vals['ar1_corr']:.3f} | GPH55={vals['gph_d_p55']:+.3f} | BDS2={vals['bds2_stat']:+5.2f} | DET={vals['rqa_det']:.3f}")

    # Part D: Saving-volatility nonlinear & saving x memory HAC audit on harmonized annual WDI
    print("\n[4/4] Testing saving-volatility nonlinearity & saving x memory interaction (WDI annual, HAC)...")
    sav_res = run_saving_volatility_hac_audit(ann_df)
    print(json.dumps(sav_res, indent=2))

    elapsed = round(time.time() - t0, 2)
    out = {
        "experiment_id": "EXP-P4-02",
        "runtime_seconds": elapsed,
        "synthetic_discriminatory_controls": ctrl_res,
        "empirical_us_china_quarterly": emp_res,
        "historical_era_comparisons": era_res,
        "saving_volatility_hac_annual_wdi": sav_res,
    }
    json_path = os.path.join(ROOT, "results", "exp04_phase4_empirical_dynamics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nCOMPLETED EXP-P4-02 in {elapsed:.2f}s -> saved {json_path}")


if __name__ == "__main__":
    main()
