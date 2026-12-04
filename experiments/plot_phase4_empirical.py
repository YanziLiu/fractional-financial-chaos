"""Phase 4 empirical figures (Fig. 6, Figs. S4-S5) from data/processed/*.csv and
results/exp04_phase4_*.json. Every plotted number is read from those files.

Style: src/plot_style.py (reference-manuscript standard).
Outputs:
  - figures/fig_p4_01_data_and_identifiability.{pdf,png}
  - figures/fig_p4_02_controls_iaaft_and_saving_hac.{pdf,png}
  - figures/fig_p4_03_fair_2x2_forecast_benchmark.{pdf,png}
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches
import matplotlib.ticker
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from src.plot_style import (
    ANNOT_SIZE,
    PAL_BLACK,
    PAL_BLUE,
    PAL_CYAN,
    PAL_DARK,
    PAL_GRAY,
    PAL_GREEN,
    PAL_MAGENTA,
    PAL_ORANGE,
    PAL_PURPLE,
    PAL_RED,
    FIG_W,
    add_corner_note,
    add_panel_tag,
    apply_plot_style,
    new_figure,
    save_figure,
    style_axes,
    style_colorbar,
    style_dual_axis,
    style_legend,
)

DATA_PROC = os.path.join(ROOT, "data", "processed")
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_all_inputs():
    wdi = pd.read_csv(os.path.join(DATA_PROC, "us_china_annual_wdi_harmonized.csv"))
    us_q = pd.read_csv(os.path.join(DATA_PROC, "us_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    cn_q = pd.read_csv(os.path.join(DATA_PROC, "cn_quarterly_macro_clean.csv"), index_col="date", parse_dates=True)
    with open(os.path.join(RES_DIR, "exp04_phase4_identifiability.json"), encoding="utf-8") as f:
        id_res = json.load(f)
    with open(os.path.join(RES_DIR, "exp04_phase4_empirical_dynamics.json"), encoding="utf-8") as f:
        ed_res = json.load(f)
    with open(os.path.join(RES_DIR, "exp04_phase4_forecasting.json"), encoding="utf-8") as f:
        fc_res = json.load(f)
    return wdi, us_q, cn_q, id_res, ed_res, fc_res


def _quarter_label(ts: pd.Timestamp) -> str:
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def make_fig1(wdi, us_q, cn_q, id_res, ed_res):
    """Fig. S4: data provenance and identifiability pre-audit."""
    fig, axes = new_figure(2, 2)

    # (a) WDI annual saving and investment shares
    ax = axes[0, 0]
    us_a = wdi[wdi["country"] == "USA"].sort_values("year")
    cn_a = wdi[wdi["country"] == "CHN"].sort_values("year")
    ax.plot(us_a["year"], us_a["NY.GNS.ICTR.ZS"], color=PAL_BLUE, lw=1.3, label="US gross savings")
    ax.plot(us_a["year"], us_a["NE.GDI.FTOT.ZS"], color=PAL_CYAN, lw=1.2, ls="--", label="US fixed investment")
    ax.plot(cn_a["year"], cn_a["NY.GNS.ICTR.ZS"], color=PAL_RED, lw=1.3, label="CN gross savings")
    ax.plot(cn_a["year"], cn_a["NE.GDI.FTOT.ZS"], color=PAL_ORANGE, lw=1.2, ls="--", label="CN fixed investment")
    ax.set_xlim(1970, 2025)
    ax.set_ylim(10, 66)
    ax.set_xlabel("Year (native WDI annual)")
    ax.set_ylabel("Share of GDP (%)")
    style_axes(ax)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.7)

    # (b) quarterly policy rates, inflation and Andrews sup-F break dates
    ax = axes[0, 1]
    eq = ed_res["empirical_us_china_quarterly"]
    ax.plot(us_q.index, us_q["fedfunds"], color=PAL_BLUE, lw=1.0, label="US Fed funds rate")
    ax.plot(us_q.index, us_q["cpi_yoy_pct"], color=PAL_CYAN, lw=0.9, label="US CPI YoY")
    ax.plot(cn_q.index, cn_q["bis_policy_rate_pct"], color=PAL_RED, lw=1.1, label="CN BIS policy rate")
    ax.plot(cn_q.index, cn_q["cpi_yoy_oecd_pct"], color=PAL_ORANGE, lw=0.9, label="CN OECD CPI YoY")
    y_lo, y_hi, y_lab = -4.0, 44.0, 30.6
    for key, prefix, col in [("US_fedfunds", "US rate", PAL_BLUE), ("CN_cpi_yoy_oecd", "CN CPI", PAL_ORANGE),
                             ("CN_bis_policy_rate", "CN rate", PAL_RED)]:
        bd = eq[key].get("break_date")
        if bd:
            dt_b = pd.Timestamp(bd)
            ax.vlines(dt_b, y_lo, y_lab - 1.0, color=col, ls=":", lw=1.0)
            ax.text(dt_b, y_lab, f"{prefix}\n{_quarter_label(dt_b)}", color=col, fontsize=6.9,
                    ha="center", va="bottom", linespacing=1.1)
    ax.set_xlim(pd.Timestamp("1954-01-01"), pd.Timestamp("2026-10-01"))
    ax.set_ylim(y_lo, y_hi)
    ax.xaxis.set_major_locator(mdates.YearLocator(15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Quarter (native quarterly)")
    ax.set_ylabel("Rate / YoY inflation (%)")
    style_axes(ax, max_xticks=None)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.7)

    # (c) synthetic parameter recovery: attenuation vs observation noise
    ax = axes[1, 0]
    recs = id_res["synthetic_recovery"]
    true_alpha = id_res["true_synthetic_params"]["alpha"]
    labels_short = ["Clean\n$N$=240", "Clean\n$N$=120", "Process\n$\\sigma_p$=0.05",
                    "Obs.\nlow\n$\\sigma_o$=0.02", "Obs.\nmod.\n$\\sigma_o$=0.08",
                    "Obs.\nhigh\n$\\sigma_o$=0.20"]
    x_pos = np.arange(len(recs))
    al_means = [r["alpha_mean"] for r in recs]
    al_stds = [r["alpha_std"] for r in recs]
    r2_vals = [r["mean_r2_deriv"] for r in recs]
    ax.bar(x_pos - 0.18, al_means, width=0.34, yerr=al_stds, capsize=2.0, color=PAL_BLUE,
           edgecolor=PAL_DARK, lw=0.5, error_kw=dict(lw=0.7), label="Estimated $\\hat{\\alpha}$ ($\\pm$1 SD)")
    ax.axhline(true_alpha, color=PAL_BLACK, ls="--", lw=1.0, label=f"True $\\alpha={true_alpha:.2f}$")
    for xi, am in zip(x_pos, al_means):
        ax.text(xi - 0.18, 0.465, f"{am:.2f}", ha="center", va="bottom", fontsize=6.4, color="white",
                rotation=90)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_short, fontsize=6.6)
    ax.set_xlim(-0.55, len(recs) - 0.25)
    ax.set_ylim(0.45, 1.13)
    ax.set_ylabel("Recovered order $\\hat{\\alpha}$")
    ax2 = ax.twinx()
    ax2.plot(x_pos + 0.18, r2_vals, "s-", color=PAL_RED, ms=4.0, lw=1.3, label="Derivative $R^2_d$")
    for xi, r2 in zip(x_pos, r2_vals):
        ax2.text(xi + 0.24, r2 + 0.025, f"{r2:.2f}", ha="left", va="bottom", fontsize=6.4, color=PAL_RED)
    ax2.set_ylim(0.0, 1.45)
    ax2.set_ylabel("Derivative fit $R^2_d$")
    style_dual_axis(ax, ax2, PAL_BLUE, PAL_RED, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(c)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    style_legend(ax, handles=h1 + h2, labels=l1 + l2, loc="upper right", ncol=2, columnspacing=0.7,
                 handlelength=1.6)

    # (d) real US and China profile curves of the scale-invariant one-step level RMSE
    ax = axes[1, 1]
    real_fits = id_res["real_data_structural_fits"]
    dt_q = 0.25  # quarterly step used in EXP-P4-01
    for key, lbl, col, ls in [
        ("US_real_inv_triplet", "US core", PAL_BLUE, "-"),
        ("US_bis_credit_triplet", "US BIS", PAL_GREEN, "--"),
        ("CN_bis_credit_triplet", "CN BIS", PAL_RED, "-."),
    ]:
        rf = real_fits[key]
        pc = rf["profile_curve"]
        als = np.array([pt["alpha"] for pt in pc])
        mse_d = np.array([pt["mse_deriv"] for pt in pc])
        rmse_lvl = np.sqrt((dt_q ** (2.0 * als)) * mse_d / 3.0)
        ax.plot(als, rmse_lvl / rmse_lvl[-1], color=col, ls=ls, lw=1.4,
                label=f"{lbl}: $\\hat{{\\alpha}}={rf['frac_alpha_hat']:.2f}$, $R^2_d={rf['frac_r2_deriv']:.3f}$")
        ax.scatter([rf["frac_alpha_hat"]], [1.0], color=col, s=26, zorder=5, edgecolor=PAL_BLACK, lw=0.5)
    ax.axhline(1.0, color=PAL_GRAY, ls=":", lw=0.9)
    ax.annotate("All three minimize at the\ninteger boundary $\\hat{\\alpha}=1.00$", xy=(0.993, 0.996),
                xytext=(0.42, 0.95), fontsize=ANNOT_SIZE, color=PAL_BLACK, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=PAL_BLACK, lw=0.8))
    ax.set_xlim(0.39, 1.025)
    ax.set_ylim(0.90, 1.56)
    ax.set_xlabel("Candidate Caputo order $\\alpha$")
    ax.set_ylabel("RMSE($\\alpha$) / RMSE(1.0)")
    style_axes(ax)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p4_01_data_and_identifiability.pdf"),
        os.path.join(FIG_DIR, "fig_p4_01_data_and_identifiability.png"),
    )


def make_fig2(wdi, ed_res):
    """Fig. 6: synthetic controls, empirical IAAFT tests, era comparisons, saving-volatility HAC."""
    fig, axes = new_figure(2, 2)

    # (a) five synthetic generative controls (N=160, 199 IAAFT)
    ax = axes[0, 0]
    ctrls = ed_res["synthetic_discriminatory_controls"]
    c_order = [("AR1_Gaussian", "AR(1)\nGauss"), ("ARFIMA_d035", "ARFIMA\n$d=0.35$"),
               ("MarkovSwitching_2State", "Markov\n2-state"), ("GARCH11_StochVol", "GARCH\n(1,1)"),
               ("Caputo_Chaos_a3_al085", "Caputo\nchaos")]
    x = np.arange(len(c_order))
    bds_vals = [ctrls[k]["bds2_stat"] for k, _ in c_order]
    bds_p = [ctrls[k]["bds2_p_iaaft"] for k, _ in c_order]
    ros_vals = [ctrls[k]["rosenstein_slope"] for k, _ in c_order]
    ax.bar(x - 0.18, bds_vals, width=0.34, color=[PAL_RED if p < 0.05 else PAL_CYAN for p in bds_p],
           edgecolor=PAL_DARK, lw=0.5)
    ax.axhline(1.96, color=PAL_GRAY, ls="--", lw=0.9)
    for xi, bv, pv in zip(x, bds_vals, bds_p):
        ax.text(xi - 0.18, max(bv, 1.96) + 0.3, f"$p$={pv:.3f}", ha="center", va="bottom", fontsize=6.4,
                color=PAL_RED if pv < 0.05 else PAL_BLACK, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=7.4)
    ax.set_xlim(-0.6, len(c_order) - 0.4)
    ax.set_ylim(0.0, 22.0)
    ax.set_ylabel("Prewhitened BDS($m=2$)")
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, ros_vals, "D-", color=PAL_PURPLE, ms=3.8, lw=1.2)
    for xi, rv in zip(x, ros_vals):
        ax2.text(xi + 0.18, rv + 0.018, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.4, color=PAL_PURPLE)
    ax2.set_ylim(0.0, 0.75)
    ax2.set_ylabel("Rosenstein slope $\\hat{\\lambda}_{\\mathrm{Ros}}$")
    style_dual_axis(ax, ax2, PAL_BLACK, PAL_PURPLE, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(a)")
    handles = [
        matplotlib.patches.Patch(fc=PAL_RED, ec=PAL_DARK, lw=0.5, label="BDS, $p_{\\mathrm{IAAFT}}<0.05$"),
        matplotlib.patches.Patch(fc=PAL_CYAN, ec=PAL_DARK, lw=0.5, label="BDS, $p_{\\mathrm{IAAFT}}\\geq 0.05$"),
        Line2D([], [], color=PAL_GRAY, ls="--", lw=0.9, label="Asymptotic 5% ($z=1.96$)"),
        Line2D([], [], color=PAL_PURPLE, marker="D", ms=3.8, lw=1.2, label="Rosenstein $\\hat{\\lambda}_{\\mathrm{Ros}}$"),
    ]
    style_legend(ax, handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.9), handlelength=1.5,
                 fontsize=6.9)

    # (b) US and China quarterly series vs 199 IAAFT surrogates
    ax = axes[0, 1]
    eq = ed_res["empirical_us_china_quarterly"]
    e_order = [("US_fedfunds", "US Fed funds"), ("US_real_inv_yoy", "US real inv. YoY"),
               ("US_cpi_yoy", "US CPI YoY"), ("US_bis_credit_d4", "US BIS credit $\\Delta_4$"),
               ("CN_bis_policy_rate", "CN policy rate"), ("CN_bis_credit_d4", "CN BIS credit $\\Delta_4$"),
               ("CN_cpi_yoy_oecd", "CN OECD CPI YoY")]
    y_pos = np.arange(len(e_order))[::-1]
    ax.scatter([eq[k]["rqa_det_surr_mean"] for k, _ in e_order], y_pos, color=PAL_GRAY, marker="o", s=22,
               zorder=4)
    for yi, (k, _) in zip(y_pos, e_order):
        ds, de, dp = eq[k]["rqa_det_surr_mean"], eq[k]["rqa_det"], eq[k]["rqa_det_p_iaaft"]
        bp, bv = eq[k]["bds2_p_iaaft"], eq[k]["bds2_stat"]
        col = PAL_RED if dp < 0.05 else PAL_BLUE
        ax.plot([ds, de], [yi, yi], color=col, lw=1.3)
        ax.scatter([de], [yi], color=col, marker="s" if dp < 0.05 else "^", s=28, zorder=5)
        ax.text(max(de, ds) + 0.012, yi, f"BDS={bv:.1f} ($p$={bp:.3f})", va="center", ha="left",
                fontsize=6.6, color=PAL_RED if bp < 0.05 else PAL_BLACK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in e_order], fontsize=7.4)
    ax.set_xlim(0.76, 1.23)
    ax.set_ylim(-0.6, 8.6)
    ax.set_xlabel("RQA determinism DET (fixed RR = 10%)")
    style_axes(ax, max_yticks=None)
    ax.tick_params(axis="y", right=False)
    add_panel_tag(ax, "(b)")
    handles = [Line2D([], [], ls="none", marker="o", ms=4.0, color=PAL_GRAY, label="199 IAAFT mean"),
               Line2D([], [], ls="none", marker="s", ms=4.0, color=PAL_RED, label="DET, $p_{\\mathrm{IAAFT}}<0.05$"),
               Line2D([], [], ls="none", marker="^", ms=4.0, color=PAL_BLUE, label="DET, $p_{\\mathrm{IAAFT}}\\geq 0.05$")]
    style_legend(ax, handles=handles, loc="upper right", ncol=2, columnspacing=0.6, handlelength=1.0,
                 fontsize=6.9)

    # (c) historical era comparisons
    ax = axes[1, 0]
    eras = ed_res["historical_era_comparisons"]
    era_specs = [("US Great\nInflation\n1955–83", "US_GreatInflation_1955_1983", "fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"),
                 ("US Great\nModeration\n1984–07", "US_GreatModeration_1984_2007", "fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"),
                 ("US\nPost-GFC\n2008–26", "US_PostGFC_2008_2026", "fedfunds", "real_inv_yoy_pct", "cpi_yoy_pct"),
                 ("CN\nPre-GFC\n1996–07", "CN_PreGFC_1996_2007", "bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct"),
                 ("CN\nPost-GFC\n2008–25", "CN_PostGFC_2008_2025", "bis_policy_rate_pct", "bis_priv_credit_gdp_d4", "cpi_yoy_oecd_pct")]
    era_items = [(lbl, eras[e][p]["bds2_stat"], eras[e][i]["bds2_stat"], eras[e][c]["gph_d_p55"])
                 for lbl, e, p, i, c in era_specs]
    xe = np.arange(len(era_items))
    w = 0.25
    ax.bar(xe - w, [t[1] for t in era_items], width=w, color=PAL_BLUE, edgecolor=PAL_DARK, lw=0.5,
           label="Policy rate BDS(2)")
    ax.bar(xe, [t[2] for t in era_items], width=w, color=PAL_GREEN, edgecolor=PAL_DARK, lw=0.5,
           label="Inv./credit BDS(2)")
    ax.axhline(1.96, color=PAL_GRAY, ls="--", lw=0.9)
    ax.axhline(0.0, color=PAL_BLACK, lw=0.6)
    ax.axvline(2.5, ymax=0.78, color=PAL_BLACK, ls=":", lw=0.9)
    ax.set_xticks(xe)
    ax.set_xticklabels([t[0] for t in era_items], fontsize=6.9, linespacing=1.05)
    ax.set_xlim(-0.55, len(era_items) - 0.45)
    ax.set_ylim(-1.6, 10.2)
    ax.set_ylabel("Prewhitened BDS($m=2$)")
    ax2 = ax.twinx()
    ax2.plot(xe + w, [t[3] for t in era_items], "o--", color=PAL_RED, ms=4.0, lw=1.2,
             label="CPI GPH $\\hat{d}$ ($m=N^{0.55}$)")
    gvals = [t[3] for t in era_items]
    for k, (xi, gval) in enumerate(zip(xe, gvals)):
        prev_g = gvals[k - 1] if k > 0 else None
        next_g = gvals[k + 1] if k + 1 < len(gvals) else None
        if (prev_g is None or prev_g <= gval) and (next_g is None or next_g <= gval):
            dx, dy, ha, va = 0.0, 0.07, "center", "bottom"       # local peak: above
        elif next_g is not None and next_g > gval + 0.1:
            dx, dy, ha, va = 0.0, -0.07, "center", "top"          # next segment rises: below
        elif prev_g is not None and prev_g > gval + 0.1 and next_g is None:
            dx, dy, ha, va = 0.0, -0.07, "center", "top"
        else:
            dx, dy, ha, va = 0.06, 0.05, "left", "bottom"
        ax2.text(xi + w + dx, gval + dy, f"{gval:.2f}", ha=ha, va=va, fontsize=6.4, color=PAL_RED)
    ax2.set_ylim(-0.25, 2.35)
    ax2.set_ylabel("CPI GPH memory $\\hat{d}$")
    style_dual_axis(ax, ax2, PAL_BLACK, PAL_RED, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(c)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    style_legend(ax, handles=h1 + h2, labels=l1 + l2, loc="upper right", ncol=2, columnspacing=0.6,
                 handlelength=1.5, fontsize=6.9)

    # (d) annual WDI saving vs 5-year CPI volatility with HAC quadratic fits
    ax = axes[1, 1]
    hac = ed_res["saving_volatility_hac_annual_wdi"]
    for ccode, lbl, col, mk in [("USA", "USA 1976–2024", PAL_BLUE, "o"), ("CHN", "CHN 1993–2024", PAL_RED, "s")]:
        sub = wdi[wdi["country"] == ccode].sort_values("year").copy()
        sub["vol_cpi_5y"] = sub["FP.CPI.TOTL.ZG"].rolling(5, min_periods=5).std()
        sub = sub[["NY.GNS.ICTR.ZS", "vol_cpi_5y"]].dropna()
        xs = sub["NY.GNS.ICTR.ZS"].values
        ys = sub["vol_cpi_5y"].values
        ax.scatter(xs, ys, color=col, marker=mk, s=14, edgecolor="none")
        xc = xs - np.mean(xs)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(xs)), xc, xc ** 2]), ys, rcond=None)
        x_grid = np.linspace(xs.min(), xs.max(), 120)
        xgc = x_grid - np.mean(xs)
        p_s2 = hac[ccode]["vol_cpi_5y"]["quad_p_hac_S2"]
        b_s2 = hac[ccode]["vol_cpi_5y"]["quad_beta_S2"]
        sig_str = "$p<0.001$ (U)" if p_s2 < 0.001 else f"$p={p_s2:.3f}$ (n.s.)"
        ax.plot(x_grid, beta[0] + beta[1] * xgc + beta[2] * xgc ** 2, color=col, lw=1.4,
                label=f"{lbl}: $\\beta_{{S^2}}={b_s2:+.3f}$, {sig_str}")
    pool = hac["POOLED_US_CHN_FE"]
    p_pool = pool["vol_cpi_5y"]["fe_quad_p_hac_S2"]
    p_us_g = hac["USA"]["vol_gdp_5y"]["quad_p_hac_S2"]
    p_cn_g = hac["CHN"]["vol_gdp_5y"]["quad_p_hac_S2"]
    p_pl_g = pool["vol_gdp_5y"]["fe_quad_p_hac_S2"]
    add_corner_note(
        ax,
        f"Pooled country FE ($N={pool['n_obs']}$):\n"
        f"CPI vol. $p_{{\\mathrm{{HAC}}}}={p_pool:.3f}$ (n.s.)\n"
        f"GDP vol. $p_{{\\mathrm{{HAC}}}}$: US {p_us_g:.4f} (U),\n"
        f"CN {p_cn_g:.3f}, pooled {p_pl_g:.3f}",
        loc="upper left", boxed=True, x=0.30, y=0.79, fontsize=6.8,
    )
    ax.set_xlabel("WDI gross savings (% of GDP)")
    ax.set_ylabel("5-yr rolling CPI volatility (%)")
    ax.set_xlim(12.5, 54.0)
    ax.set_ylim(-0.4, 20.5)
    style_axes(ax)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right", fontsize=6.9, handlelength=1.6)

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p4_02_controls_iaaft_and_saving_hac.pdf"),
        os.path.join(FIG_DIR, "fig_p4_02_controls_iaaft_and_saving_hac.png"),
    )


def make_fig3(fc_res):
    """Fig. S5: complete 2x2 pseudo-real-time forecasting benchmark."""
    fig, axes = new_figure(2, 2, figsize=(FIG_W, 5.3))

    horizons = [1, 2, 4, 8]
    h_keys = [f"h{h}" for h in horizons]
    model_specs = [
        ("RW", "RW", PAL_GRAY, ":", "o"),
        ("AR1", "AR(1)", PAL_GREEN, "-", "s"),
        ("ARIMA101", "ARIMA(1,0,1)", PAL_BLUE, "-", "^"),
        ("VAR1_IntLin", "VAR(1) [int.+lin.]", PAL_CYAN, "--", "D"),
        ("FVAR_FracLin", "FVAR [frac.+lin.]", PAL_ORANGE, "--", "v"),
        ("NCM_IntNonlin", "NCM [int.+nonlin.]", PAL_MAGENTA, "-.", "P"),
        ("FNCM_FracNonlin", "FNCM [frac.+nonlin.]", PAL_RED, "-", "X"),
    ]

    # (a, b) aggregate standardized RMSE across horizons, all seven models
    for ax, key, tag, ylim, bold in [
        (axes[0, 0], "US_core", "(a)", (0.26, 0.95), ("ARIMA101", "FNCM_FracNonlin")),
        (axes[0, 1], "CN_bis", "(b)", (0.22, 1.0), ("ARIMA101", "AR1", "FNCM_FracNonlin")),
    ]:
        blk = fc_res[key]
        for m, lbl, col, ls, mk in model_specs:
            ys = [blk["horizons"][hk]["models"][m]["rmse_std"] for hk in h_keys]
            ax.plot(horizons, ys, color=col, ls=ls, marker=mk, ms=4.0, lw=1.6 if m in bold else 1.1, label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"$h={h}$Q" for h in horizons])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(0.85, 9.4)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Forecast horizon")
        ax.set_ylabel("Standardized RMSE")
        style_axes(ax, max_xticks=None)
        ax.tick_params(axis="x", which="minor", top=False, bottom=False)
        add_panel_tag(ax, tag)
        name = "US core" if key == "US_core" else "China BIS"
        add_corner_note(ax, f"{name} ($N_{{\\mathrm{{orig}}}}={blk['n_origins']}$)", loc="lower right")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=True, fancybox=False,
                     edgecolor=PAL_DARK, fontsize=7.2, handlelength=2.0, columnspacing=1.0)
    leg.get_frame().set_linewidth(0.6)

    # (c) moving-block bootstrap 95% CIs of RMSE_FNCM - RMSE_bench
    ax = axes[1, 0]
    rows = []
    for econ_k, econ_lbl in [("US_core", "US core"), ("US_bis", "US BIS"), ("CN_bis", "CN BIS")]:
        for hk, hlbl in [("h1", "$h$=1"), ("h4", "$h$=4")]:
            for bm, blbl in [("ARIMA101", "ARIMA"), ("VAR1_IntLin", "VAR(1)")]:
                hd = fc_res[econ_k]["horizons"][hk]
                diff_pt = hd["models"]["FNCM_FracNonlin"]["rmse_std"] - hd["models"][bm]["rmse_std"]
                dm_info = hd["dm_hln_tests"][f"FNCM_vs_{bm}"]
                ci_lo, ci_hi = dm_info["rmse_diff_boot_ci95"]
                rows.append((f"{econ_lbl}, {hlbl} vs {blbl}", diff_pt, ci_lo, ci_hi, dm_info["p_holm"]))
    yp = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color=PAL_BLACK, ls="--", lw=1.0)
    for yi, (lbl, pt, lo, hi, ph) in zip(yp, rows):
        col = PAL_RED if (lo > 0 or ph < 0.05) else PAL_ORANGE
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.6)
        ax.scatter([pt], [yi], color=col, s=18, zorder=5)
        if ph < 0.05:
            ax.text(hi + 0.008, yi, f"$p_H$={ph:.3f}*", va="center", ha="left", fontsize=6.6, color=PAL_RED)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax.set_xlim(-0.05, 0.43)
    ax.set_ylim(-0.7, len(rows) + 0.6)
    ax.set_xlabel("$\\Delta$RMSE (FNCM $-$ benchmark)")
    style_axes(ax, max_yticks=None)
    ax.tick_params(axis="y", right=False)
    add_panel_tag(ax, "(c)")
    ax.text(0.40, len(rows) - 0.1, "FNCM worse $\\rightarrow$", ha="right", va="center", fontsize=ANNOT_SIZE,
            color=PAL_RED)

    # (d) 2x2 factorial degradation heat map relative to linear VAR(1)
    ax = axes[1, 1]
    col_labels = ["Fractional\nFVAR$-$VAR", "Nonlinear\nNCM$-$VAR", "Combined\nFNCM$-$VAR"]
    row_labels = []
    mat = np.zeros((12, 3), dtype=float)
    r_idx = 0
    for econ_k, econ_short in [("US_core", "US core"), ("US_bis", "US BIS"), ("CN_bis", "CN BIS")]:
        for hk, hs in [("h1", "1"), ("h2", "2"), ("h4", "4"), ("h8", "8")]:
            hm = fc_res[econ_k]["horizons"][hk]["models"]
            r_var = hm["VAR1_IntLin"]["rmse_std"]
            mat[r_idx] = [hm["FVAR_FracLin"]["rmse_std"] - r_var, hm["NCM_IntNonlin"]["rmse_std"] - r_var,
                          hm["FNCM_FracNonlin"]["rmse_std"] - r_var]
            row_labels.append(f"{econ_short}, $h$={hs}")
            r_idx += 1
    norm = TwoSlopeNorm(vmin=-0.05, vcenter=0.0, vmax=float(np.max(mat)))
    im = ax.imshow(mat, cmap="jet", norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if (v > 0.22 or v < -0.03) else PAL_BLACK)
    for yline in (3.5, 7.5):
        ax.axhline(yline, color="white", lw=1.6)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(col_labels, fontsize=7.0)
    ax.set_yticks(np.arange(12))
    ax.set_yticklabels(row_labels, fontsize=7.0)
    ax.tick_params(which="both", top=False, right=False, bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    style_colorbar(cbar, "$\\Delta$RMSE vs. VAR(1)", nbins=5)
    add_panel_tag(ax, "(d)", loc="upper left", x=-0.02, y=1.0)
    ax.texts[-1].set_position((0.0, 1.07))
    ax.texts[-1].set_va("bottom")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p4_03_fair_2x2_forecast_benchmark.pdf"),
        os.path.join(FIG_DIR, "fig_p4_03_fair_2x2_forecast_benchmark.png"),
    )


def main():
    apply_plot_style()
    wdi, us_q, cn_q, id_res, ed_res, fc_res = load_all_inputs()
    make_fig1(wdi, us_q, cn_q, id_res, ed_res)
    make_fig2(wdi, ed_res)
    make_fig3(fc_res)
    print("Generated fig_p4_01 .. fig_p4_03.")


if __name__ == "__main__":
    main()
