"""Phase 5 control figures (Figs. 8-11) from results/exp05_phase5_*.{json,npz,csv}.

Style: src/plot_style.py (reference-manuscript standard).
Outputs (PDF + 300 dpi PNG):
  - figures/fig_p5_01_fair_ablation_and_stress.{pdf,png}
  - figures/fig_p5_02_historical_shock_replays.{pdf,png}
  - figures/fig_p5_03_mc200_nonzeno_and_pareto.{pdf,png}
  - figures/fig_p5_04_equilibrium_stabilization.{pdf,png}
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
from matplotlib.lines import Line2D

from src.plot_style import (
    ANNOT_SIZE,
    PAL_BLACK,
    PAL_BLUE,
    PAL_CYAN,
    PAL_DARK,
    PAL_FILL,
    PAL_GRAY,
    PAL_GREEN,
    PAL_MAGENTA,
    PAL_ORANGE,
    PAL_PURPLE,
    PAL_RED,
    VALUE_SIZE,
    add_corner_note,
    add_panel_tag,
    legend_above,
    apply_plot_style,
    new_figure,
    save_figure,
    style_axes,
    style_dual_axis,
    style_legend,
    style_colorbar,
)

RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, stem):
    save_figure(fig, os.path.join(FIG_DIR, f"{stem}.pdf"), os.path.join(FIG_DIR, f"{stem}.png"))
    print(f"Saved {stem}.{{pdf,png}}")


def make_fig1():
    """Fig. 8: fair ablation (nominal + high stress), adaptive gains, ssRMSE summary."""
    with open(os.path.join(RES_DIR, "exp05_phase5_ablation.json"), encoding="utf-8") as f:
        d = json.load(f)
    tr = np.load(os.path.join(RES_DIR, "exp05_phase5_ablation_traj.npz"))
    t = tr["t"]
    fig, axes = new_figure(2, 2)

    # (a) nominal chaotic regime
    ax = axes[0, 0]
    for m, lbl, col, ls, lw in [
        ("C0_OpenLoop", "Open loop", PAL_GRAY, ":", 1.1),
        ("C1_Tuned_Linear_PD", "Linear PD (100% upd.)", PAL_ORANGE, "--", 1.1),
        ("C2p_Periodic_ASMC", "Periodic ASMC (equal budget)", PAL_MAGENTA, ":", 1.1),
        ("C2_Continuous_ASMC", "Continuous ASMC (100% upd.)", PAL_BLUE, "-", 1.1),
        ("C4_V1_Static_ET_ASMC", "Static ET-ASMC (3.3% upd.)", PAL_CYAN, "-.", 1.1),
        ("C5_V1_Dynamic_ET_ASMC", "Dynamic ET-ASMC (3.1% upd.)", PAL_RED, "-", 1.4),
    ]:
        ax.semilogy(t, np.maximum(tr[f"nom_{m}_E_norm"], 1e-4), color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlim(0, 25)
    ax.set_ylim(6e-4, 30.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Sync error $\\|e(t)\\|_2$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(a)")
    legend_above(ax, ncol=2, fontsize=6.8, columnspacing=0.8, handlelength=1.8)

    # (b) high-disturbance stress test
    ax = axes[0, 1]
    for m, lbl, col, ls, lw in [
        ("C1_Tuned_Linear_PD", "Linear PD (ss = 0.354)", PAL_ORANGE, "--", 1.1),
        ("C3_FixedGain_StaticET", "Fixed-gain ET (ss = 0.305)", PAL_PURPLE, "-.", 1.1),
        ("C2p_Periodic_ASMC", "Periodic ASMC (ss = 0.197)", PAL_GRAY, ":", 1.1),
        ("C2_Continuous_ASMC", "Continuous ASMC (ss = 0.029)", PAL_BLUE, "-", 1.1),
        ("C5_V1_Dynamic_ET_ASMC", "Dynamic ET-ASMC (ss = 0.029, 89.9% saving)", PAL_RED, "-", 1.4),
    ]:
        ax.semilogy(t, np.maximum(tr[f"stress_{m}_E_norm"], 1e-4), color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlim(0, 25)
    ax.set_ylim(4e-4, 1e2)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Sync error $\\|e(t)\\|_2$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (c) adaptive gain learning under stress + dynamic inter-event intervals
    ax = axes[1, 0]
    ax.plot(t, tr["stress_C3_FixedGain_StaticET_RHO_mean"], color=PAL_PURPLE, ls=":", lw=1.3,
            label="Fixed-gain ET ($\\bar{\\hat{\\rho}}\\equiv 0$)")
    ax.plot(t, tr["stress_C2_Continuous_ASMC_RHO_mean"], color=PAL_BLUE, ls="--", lw=1.3,
            label="Continuous ASMC $\\bar{\\hat{\\rho}}(t)$")
    ax.plot(t, tr["stress_C5_V1_Dynamic_ET_ASMC_RHO_mean"], color=PAL_RED, lw=1.4,
            label="Dynamic ET-ASMC $\\bar{\\hat{\\rho}}(t)$")
    ax.set_xlim(0, 25)
    ax.set_ylim(-0.1, 4.2)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Mean adaptive bound $\\bar{\\hat{\\rho}}(t)$")
    ax2 = ax.twinx()
    tt = tr["stress_C5_V1_Dynamic_ET_ASMC_trig"]
    ax2.vlines(tt[1:], 0.0, np.diff(tt), color=PAL_GREEN, lw=0.6, label="Dynamic inter-event intervals")
    ax2.set_ylim(0.0, 0.5)
    ax2.set_ylabel("Inter-event interval $\\Delta t_k$")
    style_dual_axis(ax, ax2, PAL_BLACK, PAL_GREEN)
    add_panel_tag(ax, "(c)")
    h1, l1 = ax.get_legend_handles_labels()
    h2 = [Line2D([], [], color=PAL_GREEN, lw=1.0)]
    style_legend(ax, handles=h1 + h2, labels=l1 + ["Dynamic inter-event intervals"], loc="upper right")

    # (d) steady-state RMSE summary + PECE vs full-GL check
    ax = axes[1, 1]
    bar_modes = [("C1_Tuned_Linear_PD", "Linear\nPD"), ("C2p_Periodic_ASMC", "Periodic\nASMC"),
                 ("C3_FixedGain_StaticET", "Fixed\nET"), ("C2_Continuous_ASMC", "Cont.\nASMC"),
                 ("C4q_QuadStatic_ET_ASMC", "Quad.\nstatic"), ("C5_V1_Dynamic_ET_ASMC", "Dynamic\nET")]
    x = np.arange(len(bar_modes))
    w = 0.36
    nom_vals = [d["nominal_ablation"][m]["ss_rmse_e"] for m, _ in bar_modes]
    str_vals = [d["high_stress_ablation"][m]["ss_rmse_e"] for m, _ in bar_modes]
    ax.bar(x - w / 2, nom_vals, width=w, color=PAL_BLUE, edgecolor=PAL_DARK, lw=0.5, label="Nominal regime")
    ax.bar(x + w / 2, str_vals, width=w, color=PAL_RED, edgecolor=PAL_DARK, lw=0.5, label="High-stress regime")
    for xi, nv, sv in zip(x, nom_vals, str_vals):
        ax.text(xi - w / 2, nv + 0.008, f"{nv:.3f}", ha="center", va="bottom", fontsize=VALUE_SIZE,
                color=PAL_BLUE, rotation=90)
        ax.text(xi + w / 2, sv + 0.008, f"{sv:.3f}", ha="center", va="bottom", fontsize=VALUE_SIZE,
                color=PAL_RED, rotation=90)
    gc = d["pece_vs_gl_crosscheck"]["high_stress"]["C5_V1_Dynamic_ET_ASMC"]
    add_corner_note(
        ax,
        "PECE vs. full GL\n(dynamic ET, stress):\n"
        f"ssRMSE {gc['pece_ss_rmse']:.4f} vs. {gc['gl_ss_rmse']:.4f}\n"
        f"max $|\\Delta\\|e\\||={gc['max_abs_err_norm_diff']:.4f}$\n"
        f"$V\\leq V_{{\\mathrm{{env}}}}$: {gc['gl_lyap_env_holds']}",
        loc="lower right", boxed=True, y=0.20, fontsize=6.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bar_modes], fontsize=7.4)
    ax.set_xlim(-0.6, len(bar_modes) - 0.4)
    ax.set_ylim(0.0, 0.66)
    ax.set_ylabel("Steady-state sync RMSE")
    style_axes(ax, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.8)

    _save(fig, "fig_p5_01_fair_ablation_and_stress")


def make_fig2():
    """Fig. 9: harmonized historical crisis-shock replays."""
    with open(os.path.join(RES_DIR, "exp05_phase5_historical_replays.json"), encoding="utf-8") as f:
        d = json.load(f)
    tr = np.load(os.path.join(RES_DIR, "exp05_phase5_historical_replays_traj.npz"))
    t = tr["t"]
    w_order = [("US_Volcker_1979_1984", "US Volcker\n1979–84", PAL_BLUE),
               ("US_GFC_2007_2011", "US GFC\n2007–11", PAL_CYAN),
               ("US_COVID_2020_2023", "US COVID\n2020–23", PAL_RED),
               ("CN_Stimulus_2008_2012", "CN stimulus\n2008–12", PAL_ORANGE),
               ("CN_Slowdown_2020_2024", "CN slowdown\n2020–24", PAL_GREEN)]
    fig, axes = new_figure(2, 2)

    # (a) empirical-scale shock waveforms
    ax = axes[0, 0]
    for wid, lbl, col in w_order:
        pk = d["replays"]["empirical_scale"][wid]["waveform"]["applied_peak_l2"]
        ax.plot(t, tr[f"empirical_scale_{wid}_d_norm"], color=col, lw=1.1,
                label=f"{lbl.replace(chr(10), ' ')} (peak {pk:.2f})")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 10.0)
    ax.set_xlabel("Replay time $t$")
    ax.set_ylabel("Shock norm $\\|d(t)+\\Delta f\\|_2$")
    style_axes(ax)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    x = np.arange(len(w_order))
    w = 0.26
    modes = [("C1_Tuned_Linear_PD", PAL_ORANGE), ("C2_Continuous_ASMC", PAL_BLUE), ("C5_V1_Dynamic_ET_ASMC", PAL_RED)]

    def _replay_bars(ax, block, ylim):
        vals = {m: [block[wid]["controllers"][m]["crisis_window_rmse_e"] for wid, _, _ in w_order] for m, _ in modes}
        sav = [block[wid]["controllers"]["C5_V1_Dynamic_ET_ASMC"]["update_saving_pct"] for wid, _, _ in w_order]
        labels = ["Linear PD (0% saving)", "Continuous ASMC (0% saving)",
                  f"Dynamic ET-ASMC ({min(sav):.1f}–{max(sav):.1f}% saving)"]
        for k, ((m, col), lbl) in enumerate(zip(modes, labels)):
            ax.bar(x + (k - 1) * w, vals[m], width=w, color=col, edgecolor=PAL_DARK, lw=0.5, label=lbl)
        for xi, vd, sv in zip(x, vals["C5_V1_Dynamic_ET_ASMC"], sav):
            ax.text(xi + w, vd + 0.02 * ylim, f"{vd:.3f} ({sv:.1f}%)", ha="center", va="bottom",
                    fontsize=VALUE_SIZE, color=PAL_RED, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in w_order], fontsize=6.4)
        ax.set_xlim(-0.55, len(w_order) - 0.45)
        ax.set_ylim(0, ylim)
        ax.set_ylabel("Crisis-window sync RMSE")
        style_axes(ax, max_xticks=None)
        ax.tick_params(axis="x", top=False)

    # (b) matched-peak replay
    ax = axes[0, 1]
    _replay_bars(ax, d["replays"]["matched_peak"], 0.24)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (c) empirical-scale replay
    ax = axes[1, 0]
    _replay_bars(ax, d["replays"]["empirical_scale"], 0.56)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (d) time-domain rejection of the US COVID shock
    ax = axes[1, 1]
    wid = "US_COVID_2020_2023"
    ax.plot(t, tr[f"empirical_scale_{wid}_C1_Tuned_Linear_PD_e_norm"], color=PAL_ORANGE, ls="--", lw=1.2,
            label="Linear PD (max 0.808)")
    ax.plot(t, tr[f"empirical_scale_{wid}_C5_V1_Dynamic_ET_ASMC_e_norm"], color=PAL_RED, lw=1.3,
            label="Dynamic ET-ASMC (max 0.327, 336 upd.)")
    ax2 = ax.twinx()
    # crisis window and shock profile live on the back axis so the error curves stay on top
    ax2.axvspan(2.0, 23.0, color="#EDEDED", zorder=0, lw=0)
    ax2.fill_between(t, 0, tr[f"empirical_scale_{wid}_d_norm"], color=PAL_FILL, lw=0, zorder=1)
    ax2.plot(t, tr[f"empirical_scale_{wid}_d_norm"], color=PAL_BLUE, lw=0.9, zorder=2)
    ax2.set_ylim(0, 9.5)
    ax2.set_ylabel("Disturbance $\\|d(t)\\|_2$")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlim(1.5, 24.5)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("Replay time $t$")
    ax.set_ylabel("Sync error $\\|e(t)\\|_2$")
    style_dual_axis(ax, ax2, PAL_BLACK, PAL_BLUE)
    add_panel_tag(ax, "(d)")
    h1, l1 = ax.get_legend_handles_labels()
    extra = [matplotlib.patches.Patch(fc=PAL_FILL, ec=PAL_BLUE, lw=0.8),
             matplotlib.patches.Patch(fc="#EDEDED", lw=0)]
    style_legend(ax, handles=h1 + extra,
                 labels=l1 + ["US COVID $\\|d(t)\\|_2$ (right axis)", "Active crisis window"],
                 loc="upper right", fontsize=6.9)

    _save(fig, "fig_p5_02_historical_shock_replays")


def make_fig3():
    """Fig. 10: 200-run Monte Carlo non-Zeno audit and uniform Pareto/sensitivity sweeps."""
    with open(os.path.join(RES_DIR, "exp05_phase5_mc_and_pareto.json"), encoding="utf-8") as f:
        d = json.load(f)
    df_mc = pd.read_csv(os.path.join(RES_DIR, "exp05_phase5_mc200_table.csv"))
    fig, axes = new_figure(2, 2)

    # (a) 200-run steady-state RMSE by regime
    ax = axes[0, 0]
    reg_specs = [("R3_Canonical_HighA", "R3 high $a$\n($n=50$)", PAL_BLUE),
                 ("R3_LowA_Chaos", "R3 low $a$\n($n=50$)", PAL_CYAN),
                 ("R2b_Multistable_Regime", "R2b multi.\n($n=50$)", PAL_ORANGE),
                 ("R4_SubUnityC_Chaos", "R4 sub-1 $c$\n($n=50$)", PAL_GREEN)]
    bp = ax.boxplot([df_mc[df_mc["regime"] == rk]["ss_rmse_e"].values for rk, _, _ in reg_specs],
                    patch_artist=True, widths=0.5, medianprops=dict(color=PAL_BLACK, lw=1.3),
                    flierprops=dict(marker="o", ms=3.0, mec=PAL_BLACK, mfc="none", mew=0.6),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch, (_, _, col) in zip(bp["boxes"], reg_specs):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    ax.set_xticks(np.arange(1, len(reg_specs) + 1))
    ax.set_xticklabels([lbl for _, lbl, _ in reg_specs], fontsize=7.4)
    ax.set_ylim(0.0, 0.118)
    ax.set_ylabel("Steady-state sync RMSE")
    style_axes(ax, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(a)")
    ms = d["mc_summary"]
    add_corner_note(
        ax,
        "200/200 $V\\leq V_{\\mathrm{env}}$ and dual bound hold\n"
        f"200/200 $\\eta(t)\\geq 0$; saving {ms['update_saving_mean_pct']:.2f}%\n"
        f"Median ssRMSE $={ms['ss_rmse_median']:.4f}$",
        loc="upper right", boxed=True, fontsize=6.8,
    )

    # (b) non-Zeno T_min/dt audit (200 dynamic vs 40 paired static)
    ax = axes[0, 1]
    dyn_ratios = df_mc["min_iet_over_dt"].values
    stat_ratios = np.array([r["stat_min_iet_dt"] for r in d["static_vs_dynamic_paired_40"]])
    bins = np.arange(0.5, 22.5, 1.0)
    n_stat_floor = int(np.sum(stat_ratios <= 1.0))
    n_dyn_floor = int(np.sum(dyn_ratios <= 1.0))
    ax.hist(stat_ratios, bins=bins, density=True, color=PAL_BLUE, alpha=0.75, edgecolor=PAL_DARK, lw=0.5,
            label=f"Static ET ($n={len(stat_ratios)}$: {n_stat_floor}/{len(stat_ratios)} hit $1\\times\\Delta t$)")
    ax.hist(dyn_ratios, bins=bins, density=True, color=PAL_RED, alpha=0.6, edgecolor=PAL_DARK, lw=0.6,
            label=f"Dynamic ET ($n={len(dyn_ratios)}$: {n_dyn_floor}/{len(dyn_ratios)} hit $1\\times\\Delta t$)")
    ax.axvline(1.0, color=PAL_BLACK, ls="--", lw=1.0, label="Discrete floor ($1.0\\times\\Delta t$)")
    ax.set_xlim(-1.2, 22.5)
    ax.set_ylim(0.0, 0.95)
    ax.set_xlabel("Minimum inter-event ratio $T_{\\min}/\\Delta t$ ($\\Delta t=0.005$)")
    ax.set_ylabel("Empirical density")
    style_axes(ax)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", fontsize=6.9)
    wr = d["worst_case_dt_refinement"]
    inset_txt = "Worst case (run #25), $\\Delta t$ refinement:\n" + "\n".join(
        f"$\\Delta t={r['dt']:.5f}$: $T_{{\\min}}={r['min_iet']:.5f}$ ({r['min_iet_over_dt']:.0f}$\\times\\Delta t$)"
        for r in wr)
    add_corner_note(ax, inset_txt, loc="upper right", boxed=True, y=0.70, fontsize=6.7)

    # (c) uniform (dt=0.005, T=20) update-saving vs accuracy Pareto front
    ax = axes[1, 0]
    pr = d["pareto_uniform_sweep"]
    p_st = [r for r in pr if r["variant"] == "V1_static_eu"]
    p_dy = [r for r in pr if r["variant"] == "V1_dynamic_eu"]
    ax.plot([r["update_saving_pct"] for r in p_st], [r["ss_rmse_e"] for r in p_st], color=PAL_BLUE, ls="--",
            marker="o", ms=4.0, lw=1.3, label="Static ET-ASMC (hits $1\\times\\Delta t$ for $\\delta_u\\leq 0.08$)")
    ax.plot([r["update_saving_pct"] for r in p_dy], [r["ss_rmse_e"] for r in p_dy], color=PAL_RED, ls="-",
            marker="s", ms=4.0, lw=1.4, label="Dynamic ET-ASMC ($7$–$14\\times\\Delta t$ throughout)")
    # delta_u labels placed in the empty centre of the panel, with arrows to the points
    for r, (tx, ty, ha) in zip([p_dy[0], p_dy[2], p_dy[4], p_dy[-1]],
                               [(91.6, 0.0162, "center"), (95.2, 0.0168, "right"),
                                (95.2, 0.0190, "right"), (95.2, 0.0240, "right")]):
        ax.annotate(f"$\\delta_u={r['delta_u']:g}$", xy=(r["update_saving_pct"], r["ss_rmse_e"]),
                    xytext=(tx, ty), fontsize=ANNOT_SIZE, color=PAL_RED, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="->", color=PAL_RED, lw=0.6, shrinkA=1.5, shrinkB=2.5))
    ax.set_xlim(87.5, 98.2)
    ax.set_ylim(0.0125, 0.0305)
    ax.set_xlabel("Actuator update saving (%)")
    ax.set_ylabel("Steady-state sync RMSE")
    style_axes(ax)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper left", bbox_to_anchor=(0.0, 1.03), fontsize=6.9)

    # (d) joint (beta_aux, mu_sigma) sensitivity map on the same uniform grid
    ax = axes[1, 1]
    with open(os.path.join(RES_DIR, "exp05_phase5_sensitivity_grid.json"), encoding="utf-8") as f:
        sg = json.load(f)
    bg, mg = sg["beta_aux_grid"], sg["mu_sigma_grid"]
    cell = {(r["beta_aux"], r["mu_sigma"]): r for r in sg["rows"]}
    Z = np.array([[cell[(float(bv), float(mv))]["ss_rmse_e"] for bv in bg] for mv in mg])
    im = ax.imshow(1e2 * Z, origin="lower", aspect="auto", cmap="jet", interpolation="nearest",
                   extent=[-0.5, len(bg) - 0.5, -0.5, len(mg) - 0.5])
    for iy, mv in enumerate(mg):
        for ix, bv in enumerate(bg):
            r = cell[(float(bv), float(mv))]
            rgb = im.cmap(im.norm(1e2 * r["ss_rmse_e"]))[:3]
            light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 0.6
            ax.text(ix, iy, f"{1e2 * r['ss_rmse_e']:.2f}\n{r['update_saving_pct']:.1f}%",
                    ha="center", va="center", fontsize=VALUE_SIZE, linespacing=1.1,
                    color=PAL_BLACK if light else "white")
    # nominal design (beta_aux = 1, mu_sigma = 0.15)
    ix0, iy0 = bg.index(1.0), mg.index(0.15)
    ax.add_patch(matplotlib.patches.Rectangle((ix0 - 0.5, iy0 - 0.5), 1, 1, fill=False, ec="white",
                                              lw=1.4, ls=(0, (3, 2))))
    ax.set_xticks(range(len(bg)))
    ax.set_xticklabels([f"{v:g}" for v in bg])
    ax.set_yticks(range(len(mg)))
    ax.set_yticklabels([f"{v:g}" for v in mg])
    ax.set_xlabel("Dynamic decay $\\beta_{\\mathrm{aux}}$")
    ax.set_ylabel("Adaptive leakage $\\mu_\\sigma$")
    ax.tick_params(length=2.5)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06, aspect=22)
    style_colorbar(cb, "ssRMSE ($\\times 10^{-2}$)", nbins=5)
    add_panel_tag(ax, "(d)")

    _save(fig, "fig_p5_03_mc200_nonzeno_and_pareto")


def make_fig4():
    """Fig. 11: exploratory direct stabilization to the positive-rate equilibrium E+."""
    with open(os.path.join(RES_DIR, "exp05_phase5_equilibrium_exploratory.json"), encoding="utf-8") as f:
        d = json.load(f)
    tr = np.load(os.path.join(RES_DIR, "exp05_phase5_equilibrium_traj.npz"))
    t = tr["t"]
    fig, axes = new_figure(2, 2)

    # (a) canonical chaos, disturbance-free stabilization to E+
    ax = axes[0, 0]
    for act, lbl, col, ls, lw in [
        ("uncontrolled", "Uncontrolled (chaotic attractor)", PAL_GRAY, ":", 1.1),
        ("single_u1_linear", "Single-input linear $u_1$ (100% upd.)", PAL_ORANGE, "--", 1.2),
        ("single_u1_dynamic_et", "Single-input $u_1$ ET (98.1% saving)", PAL_BLUE, "-", 1.3),
        ("full_3ch_dynamic_et", "Full 3-channel ET (97.1% saving, eff = 4.8)", PAL_RED, "-", 1.4),
    ]:
        en = np.linalg.norm(tr[f"can_disturbance_free_{act}_E"], axis=1)
        ax.semilogy(t, np.maximum(en, 1e-4), color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlim(0, 30)
    ax.set_ylim(2e-3, 200.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Distance $\\|X(t)-E_+\\|_2$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (b) persistent three-channel disturbance: componentwise deviations
    ax = axes[0, 1]
    e_u1 = np.abs(tr["can_persistent_3ch_disturbance_single_u1_dynamic_et_E"])
    e_f3 = np.abs(tr["can_persistent_3ch_disturbance_full_3ch_dynamic_et_E"])
    ax.semilogy(t, np.maximum(e_u1[:, 0], 1e-4), color=PAL_CYAN, ls="--", lw=1.1,
                label="$u_1$ only: rate $|e_1|$ (tail 0.010)")
    ax.semilogy(t, np.maximum(e_u1[:, 1], 1e-4), color=PAL_BLUE, lw=1.4,
                label="$u_1$ only: unactuated inv. $|e_2|$ (tail 0.408)")
    ax.semilogy(t, np.maximum(e_f3[:, 1], 1e-4), color=PAL_RED, lw=1.4,
                label="Full 3-ch: actuated inv. $|e_2|$ (tail 0.009)")
    ax.semilogy(t, np.maximum(e_f3[:, 0], 1e-4), color=PAL_GREEN, ls=":", lw=1.2,
                label="Full 3-ch: rate $|e_1|$ (tail 0.009)")
    ax.set_xlim(0, 30)
    ax.set_ylim(1e-3, 150.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Deviation from $E_+$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (c) R2b supercritical crisis-tipping rescue
    ax = axes[1, 0]
    for act, lbl, col, ls, lw in [
        ("uncontrolled", "Uncontrolled (tips into chaos)", PAL_GRAY, ":", 1.2),
        ("single_u1_linear", "Single-input linear $u_1$ (100% upd.)", PAL_ORANGE, "--", 1.2),
        ("single_u1_dynamic_et", "Single-input $u_1$ ET (106 trig., 98.2% saving)", PAL_BLUE, "-", 1.3),
        ("full_3ch_dynamic_et", "Full 3-channel ET (173 trig., 97.1% saving)", PAL_RED, "-", 1.4),
    ]:
        en = np.linalg.norm(tr[f"r2b_{act}_E"], axis=1)
        ax.semilogy(t, np.maximum(en, 1e-4), color=col, ls=ls, lw=lw, label=lbl)
    ax.set_xlim(0, 30)
    ax.set_ylim(5e-4, 400.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Distance $\\|X(t)-E_+\\|_2$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper right", fontsize=6.9)

    # (d) (x1, x2) phase portrait of the R2b rescue
    ax = axes[1, 1]
    X_unc = tr["r2b_uncontrolled_X"]
    X_u1 = tr["r2b_single_u1_dynamic_et_X"]
    X_f3 = tr["r2b_full_3ch_dynamic_et_X"]
    E_r2b = np.array(d["r2b_tipping_rescue"]["uncontrolled"]["E_plus"])
    ax.plot(X_unc[:, 0], X_unc[:, 1], color=PAL_GRAY, lw=0.6, label="Uncontrolled escape to chaos")
    ax.plot(X_u1[:, 0], X_u1[:, 1], color=PAL_BLUE, lw=1.3, label="Single-input $u_1$ ET rescue")
    ax.plot(X_f3[:, 0], X_f3[:, 1], color=PAL_RED, lw=1.4, label="Full 3-channel ET rescue")
    ax.scatter([X_unc[0, 0]], [X_unc[0, 1]], color=PAL_ORANGE, marker="D", s=30, zorder=6, edgecolor=PAL_BLACK,
               lw=0.6, label="Shocked initial state")
    ax.scatter([E_r2b[0]], [E_r2b[1]], color=PAL_GREEN, marker="*", s=90, zorder=7, edgecolor=PAL_BLACK, lw=0.6,
               label="Equilibrium $E_+$")
    ax.set_xlim(-2.35, 2.9)
    ax.set_ylim(-0.85, 4.7)
    ax.set_xlabel("Interest rate $x_1$")
    ax.set_ylabel("Investment demand $x_2$")
    style_axes(ax)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right", ncol=2, fontsize=6.8, columnspacing=0.6, handlelength=1.6)

    _save(fig, "fig_p5_04_equilibrium_stabilization")


def main():
    apply_plot_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
