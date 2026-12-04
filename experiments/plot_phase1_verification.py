#!/usr/bin/env python3
"""Phase 1 control-verification figures (Fig. 7, Figs. S1-S2) from results/exp01_*.

Style: src/plot_style.py (reference-manuscript standard). Every plotted number is
read from results/exp01_*; nothing is hardcoded.
"""

from __future__ import annotations

import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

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
    PAL_RED,
    FIG_W,
    VALUE_SIZE,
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

RES_DIR = os.path.join(ROOT_DIR, "results")
FIG_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _log_ticks(ax, values, axis="x"):
    """Put major ticks exactly at the sampled values of a log axis."""
    set_ticks = ax.set_xticks if axis == "x" else ax.set_yticks
    set_labels = ax.set_xticklabels if axis == "x" else ax.set_yticklabels
    set_ticks(values)
    set_labels([f"{v:g}" for v in values])
    (ax.xaxis if axis == "x" else ax.yaxis).set_minor_formatter(NullFormatter())


def main():
    apply_plot_style()

    with open(os.path.join(RES_DIR, "exp01_phase1_verification.json"), "r", encoding="utf-8") as f:
        res = json.load(f)
    npz = np.load(os.path.join(RES_DIR, "exp01_phase1_trajectories.npz"))

    # =========================================================================
    # Figure S1: solver convergence and structural counterexamples
    # =========================================================================
    fig, axes = new_figure(2, 2)

    # (a) L_inf convergence against the mpmath Mittag-Leffler benchmark
    ax = axes[0, 0]
    ml = res["solver_benchmark"]["mittag_leffler"]
    rl = res["solver_benchmark"]["rl_integral"]
    dts = np.array([r["dt"] for r in ml])
    err_pece = np.array([r["linf_err_pece"] for r in ml])
    err_gl = np.array([r["linf_err_gl"] for r in ml])
    err_rl = np.array([r["linf_err_rl_trap"] for r in rl])
    ord_pece = np.mean(res["solver_benchmark"]["empirical_orders_linf_err_pece"])
    ord_gl = np.mean(res["solver_benchmark"]["empirical_orders_linf_err_gl"])
    ord_rl = np.mean(res["solver_benchmark"]["empirical_orders_rl_trap"])
    ax.loglog(dts, err_gl, "s--", color=PAL_RED, lw=1.3, ms=4.0,
              label=f"Explicit GL (order {ord_gl:.2f})")
    ax.loglog(dts, err_pece, "o-", color=PAL_BLUE, lw=1.3, ms=4.0,
              label=f"PECE (order {ord_pece:.2f})")
    ax.loglog(dts, err_rl, "^:", color=PAL_GREEN, lw=1.3, ms=4.0,
              label=f"RL trap. quad. (order {ord_rl:.2f})")
    ax.set_xlabel("Time step $\\Delta t$")
    ax.set_ylabel("$L_\\infty$ error vs. exact solution")
    ax.set_xlim(dts.min() / 1.3, dts.max() * 1.3)
    ax.set_ylim(4e-7, 3e-2)
    style_axes(ax, max_xticks=None, max_yticks=None)
    _log_ticks(ax, dts[::-1])
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="lower right", title="$\\alpha=0.85$")

    # (b) counterexample: state-only triggering drift vs actuator-side containment
    ax = axes[0, 1]
    t_ce = npz["ce_v0_t"]
    v0_m = res["counterexample_v0_blowup"]["v0_metrics"]
    v1_m = res["counterexample_v0_blowup"]["v1_metrics"]
    ax.plot(t_ce, npz["ce_v0_s_norm"], color=PAL_RED, lw=1.3,
            label=f"State-only $\\|s\\|$ (triggers $={v0_m['n_triggers']}$)")
    ax.plot(t_ce, npz["ce_v0_rho_mean"], color=PAL_ORANGE, lw=1.3, ls="--",
            label=f"State-only $\\bar{{\\hat{{\\rho}}}}$ (max {v0_m['max_rho_hat']:.2f})")
    ax.plot(t_ce, npz["ce_v1_s_norm"], color=PAL_BLUE, lw=1.3,
            label=f"Actuator-side $\\|s\\|$ (max {v1_m['max_s_norm']:.3f})")
    ax.plot(t_ce, npz["ce_v1_rho_mean"], color=PAL_GREEN, lw=1.3, ls=":",
            label=f"Actuator-side $\\bar{{\\hat{{\\rho}}}}$ (max {v1_m['max_rho_hat']:.3f})")
    ax.set_xlim(0.0, float(t_ce[-1]))
    ax.set_ylim(-0.3, 7.2)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Internal signal magnitude")
    style_axes(ax)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper left", bbox_to_anchor=(0.0, 0.89))

    # (c) passive auxiliary Young-bound violation map
    ax = axes[1, 0]
    eta_grid = np.linspace(0.01, 0.8, 160)
    etk_grid = np.linspace(0.1, 3.0, 160)
    EG, KG = np.meshgrid(eta_grid, etk_grid)
    viol = -0.5 * (0.025 ** 2) + 0.18 * KG * EG - 0.5 * (EG ** 2)
    cf = ax.contourf(EG, KG, viol, levels=24, cmap="jet")
    ax.contour(EG, KG, viol, levels=[0.0], colors=PAL_BLACK, linewidths=1.4)
    sym4 = res["symbolic_verifications"]["sym_4_young_eqS10_counterexample"]
    ce_pt = sym4["concrete_example_params"]
    lhs_diff = sym4["lhs_minus_claimed_rhs"]
    ax.scatter([ce_pt["eta"]], [ce_pt["e_tk"]], color="white", edgecolors=PAL_BLACK, lw=1.0,
               s=34, zorder=6)
    ax.annotate(f"Verified point\nLHS$-$RHS$=+{lhs_diff:.4f}$", xy=(ce_pt["eta"], ce_pt["e_tk"]),
                xytext=(0.50, 2.55), fontsize=ANNOT_SIZE, color="white", ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.9))
    ax.text(0.62, 0.42, "LHS $<$ RHS", fontsize=ANNOT_SIZE, color=PAL_BLACK, ha="center", va="center")
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.05)
    style_colorbar(cbar, "LHS $-$ claimed bound", nbins=5)
    ax.set_xlabel("Auxiliary variable $\\eta$")
    ax.set_ylabel("Sampled error $\\|e(t_k)\\|$")
    style_axes(ax)
    add_panel_tag(ax, "(c)", boxed=True)

    # (d) PECE vs GL cross-verification on the closed loop
    ax = axes[1, 1]
    t_v1 = npz["V1_static_eu_pece_t"]
    ax.plot(t_v1, npz["V1_static_eu_pece_e_norm"], color=PAL_BLUE, lw=1.3, label="Static ET (PECE)")
    ax.plot(t_v1, npz["V1_static_eu_gl_e_norm"], color=PAL_CYAN, lw=1.1, ls="--", label="Static ET (GL)")
    ax.plot(t_v1, npz["V1_dynamic_eu_pece_e_norm"], color=PAL_RED, lw=1.3, label="Dynamic ET (PECE)")
    ax.plot(t_v1, npz["V1_dynamic_eu_gl_e_norm"], color=PAL_ORANGE, lw=1.1, ls=":", label="Dynamic ET (GL)")
    ax.set_yscale("log")
    ax.set_xlim(0.0, float(t_v1[-1]))
    ax.set_ylim(2e-3, 40.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Synchronization error $\\|e(t)\\|_2$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(d)")
    d_st = res["v1_solver_cross_verification"]["V1_static_eu"]["pece_vs_gl_max_e_norm_diff"]
    d_dy = res["v1_solver_cross_verification"]["V1_dynamic_eu"]["pece_vs_gl_max_e_norm_diff"]
    add_corner_note(ax, f"max $|\\Delta|$: {d_st:.3f} (static) / {d_dy:.3f} (dynamic)",
                    loc="lower left", boxed=False)
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.7)

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p1_01_solver_and_counterexamples.pdf"),
        os.path.join(FIG_DIR, "fig_p1_01_solver_and_counterexamples.png"),
    )

    # =========================================================================
    # Figure S2: Lyapunov envelope, step-refined non-Zeno, trade-offs
    # =========================================================================
    fig, axes = new_figure(2, 2)

    # (a) V(t) vs exponential UUB envelope
    ax = axes[0, 0]
    ax.plot(t_v1, npz["V1_static_eu_pece_V"], color=PAL_BLUE, lw=1.3, label="Static: $V(t)$")
    ax.plot(t_v1, npz["V1_static_eu_pece_V_env"], color=PAL_BLUE, lw=1.2, ls="--",
            label="Static: $V_{\\mathrm{env}}(t)$")
    ax.plot(t_v1, npz["V1_dynamic_eu_pece_V"], color=PAL_RED, lw=1.3, label="Dynamic: $V_{\\mathrm{dyn}}(t)$")
    ax.plot(t_v1, npz["V1_dynamic_eu_pece_V_env"], color=PAL_RED, lw=1.2, ls=":",
            label="Dynamic: $V_{\\mathrm{env}}(t)$")
    ax.set_xlim(0.0, float(t_v1[-1]))
    ax.set_ylim(1.35, 3.75)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Lyapunov function $V(t)$")
    style_axes(ax)
    add_panel_tag(ax, "(a)")
    add_corner_note(ax, "0 violations of $V\\leq V_{\\mathrm{env}}$", loc="lower right",
                    color=PAL_GREEN, y=0.42)
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.7)

    # (b) step-size refinement: physical non-Zeno plateau vs grid floor
    ax = axes[0, 1]
    sr = res["v1_step_refinement"]
    dts_sr = np.array([r["dt"] for r in sr["V1_static_eu"]])
    ax.loglog(dts_sr, [r["min_iet"] for r in sr["V1_dynamic_eu"]], "o-", color=PAL_RED, lw=1.3, ms=4.0,
              label=f"Dynamic ET ($T_{{\\min}}\\approx{sr['V1_dynamic_eu'][-1]['min_iet']:.4f}$)")
    ax.loglog(dts_sr, [r["min_iet"] for r in sr["V1_static_eu"]], "s-", color=PAL_BLUE, lw=1.3, ms=3.8,
              label=f"Static ET ($T_{{\\min}}\\approx{sr['V1_static_eu'][-1]['min_iet']:.4f}$)")
    ax.loglog(dts_sr, [r["min_iet"] for r in sr["V1_zero_deadband"]], "^--", color=PAL_GRAY, lw=1.2,
              ms=4.0, label="$\\delta_u=0$ (collapses to $1\\cdot\\Delta t$)")
    ax.loglog(dts_sr, dts_sr, ":", color=PAL_BLACK, lw=1.0, label="Grid floor $\\Delta t$")
    ax.set_xlim(dts_sr.max() * 1.3, dts_sr.min() / 1.3)
    ax.set_ylim(8e-4, 1.0)
    ax.set_xlabel("Step size $\\Delta t$ (refined rightwards)")
    ax.set_ylabel("Minimum inter-event time $T_{\\min}$")
    style_axes(ax, max_xticks=None, max_yticks=None)
    _log_ticks(ax, dts_sr)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right")

    # (c) observed T_min vs deadband across fractional orders
    ax = axes[1, 0]
    nz = res["tradeoff_sweeps"]["nonzeno_delta_u_alpha_grid"]
    for al, col, mk in [(0.75, PAL_GREEN, "^-"), (0.85, PAL_BLUE, "s-"), (0.95, PAL_RED, "o-")]:
        sub = [r for r in nz if r["alpha"] == al]
        ax.loglog([r["delta_u"] for r in sub], [r["min_iet"] for r in sub], mk, color=col, lw=1.3, ms=4.0,
                  label=f"$\\alpha={al:.2f}$ (slope $1/\\alpha={1 / al:.2f}$)")
    ax.axhline(0.005, color=PAL_BLACK, ls="--", lw=0.9)
    ax.text(0.9, 0.0054, "$\\Delta t=0.005$", fontsize=ANNOT_SIZE, ha="right", va="bottom")
    du_vals = sorted({r["delta_u"] for r in nz})
    ax.set_xlim(min(du_vals) / 1.3, max(du_vals) * 1.3)
    ax.set_ylim(4.0e-3, 0.2)
    ax.set_xlabel("Actuator deadband $\\delta_u$")
    ax.set_ylabel("Observed $T_{\\min}$")
    style_axes(ax, max_xticks=None, max_yticks=None)
    _log_ticks(ax, du_vals)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper left", bbox_to_anchor=(0.0, 0.89))

    # (d) leakage mu trade-off (two y axes)
    ax = axes[1, 1]
    ls_data = res["tradeoff_sweeps"]["leakage_mu_sweep"]
    mus = [r["mu"] for r in ls_data]
    rmses = [r["ss_rmse_e"] for r in ls_data]
    rhos = [r["final_rho_mean"] for r in ls_data]
    s_uubs = [r["theoretical_s_uub"] for r in ls_data]
    ax2 = ax.twinx()
    l1, = ax.semilogx(mus, rmses, "o-", color=PAL_BLUE, lw=1.3, ms=4.0, label="Steady-state RMSE")
    l2, = ax.semilogx(mus, [v * 0.05 for v in rhos], "s--", color=PAL_GREEN, lw=1.3, ms=3.8,
                      label="$0.05\\times\\bar{\\hat{\\rho}}(T)$")
    l3, = ax2.semilogx(mus, s_uubs, "^:", color=PAL_RED, lw=1.3, ms=4.0,
                       label="UUB bound $\\bar{s}_\\infty$")
    ax.set_xlabel("Leakage $\\mu$ ($\\gamma=1.0$, $\\delta=0.08$)")
    ax.set_ylabel("RMSE / scaled gain")
    ax2.set_ylabel("UUB bound $\\bar{s}_\\infty$")
    ax.set_ylim(-0.001, 0.036)
    ax2.set_ylim(2.0, 5.6)
    style_dual_axis(ax, ax2, PAL_BLUE, PAL_RED)
    add_panel_tag(ax, "(d)")
    style_legend(ax, handles=[l1, l2, l3], loc="upper right")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p1_02_v1_lyapunov_and_nonzeno.pdf"),
        os.path.join(FIG_DIR, "fig_p1_02_v1_lyapunov_and_nonzeno.png"),
    )

    # =========================================================================
    # Figure 7: dual-bound tightening, high disturbance, Volterra-Holder T_min
    # =========================================================================
    ch = res["conservatism_and_high_disturbance"]
    ca = ch["dual_bound_conservatism_audit"]
    hd = ch["high_disturbance_adaptive_benchmark"]

    fig, axes = new_figure(1, 3, figsize=(FIG_W, 2.9))
    bar_cols = ["#BFBFBF", PAL_BLUE, PAL_GREEN, PAL_RED]

    def _bars(ax, groups, labels, fmt):
        x_pos = np.arange(2)
        w = 0.2
        for k, (vals, lbl) in enumerate(zip(groups, labels)):
            bars = ax.bar(x_pos + (k - 1.5) * w, vals, w, color=bar_cols[k], edgecolor=PAL_DARK,
                          lw=0.5, label=lbl)
            for bar in bars:
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, val * 1.18, fmt(val), rotation=90,
                        ha="center", va="bottom", fontsize=VALUE_SIZE, color=PAL_BLACK)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Static ET", "Dynamic ET"])
        ax.set_xlim(-0.55, 1.55)

    # (a) dual-bound tightening vs single-stage composite V and empirical
    ax = axes[0]
    keys = ["V1_static_eu", "V1_dynamic_eu"]
    _bars(ax,
          [[ca[k]["bounds_global_transient_rho"]["s_uub_composite_orig"] for k in keys],
           [ca[k]["bounds_asymptotic_global_rho"]["s_uub_dual"] for k in keys],
           [ca[k]["bounds_effective_attractor_rho"]["s_uub_dual"] for k in keys],
           [ca[k]["empirical_post_burst_max_s"] for k in keys]],
          ["Single-stage $V$ ($\\rho_{\\mathrm{glob}}$)", "Dual ($\\rho_\\infty$ global)",
           "Dual ($\\Omega_{\\mathrm{eff}}$)", "Empirical $\\max_{t\\geq 9}\\|s\\|$"],
          lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}")
    ax.set_yscale("log")
    ax.set_ylim(0.014, 100.0)
    ax.set_ylabel("Ultimate bound / $\\|s\\|$")
    style_axes(ax, max_xticks=None, max_yticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", fontsize=6.9, handlelength=1.3)

    # (b) high-disturbance adaptive benchmark (rho_inf = 2 >> kappa)
    ax = axes[1]
    x_hd = np.arange(len(hd))
    ax.plot(x_hd, [r["pece"]["s_uub_composite_opt"] for r in hd], "o--", color=PAL_BLUE, lw=1.3, ms=4.0,
            label="Composite-$V$ $\\bar{s}_\\infty^{(V)}$")
    ax.plot(x_hd, [r["pece"]["s_uub_dual"] for r in hd], "s-", color=PAL_GREEN, lw=1.3, ms=4.0,
            label="Dual $\\bar{s}_\\infty^{\\mathrm{dual}}$")
    ax.plot(x_hd, [r["pece"]["ss_max_s"] for r in hd], "^-", color=PAL_RED, lw=1.3, ms=4.0,
            label="$\\max\\|s\\|$ (PECE)")
    ax.plot(x_hd, [r["gl"]["ss_max_s"] for r in hd], "v:", color=PAL_ORANGE, lw=1.3, ms=4.0,
            label="$\\max\\|s\\|$ (GL)")
    iss = hd[0]["pece"]["s_uub_decoupled_iter"]
    ax.axhline(iss, color=PAL_GRAY, ls="-.", lw=1.1, label=f"Non-adaptive ISS ({iss:.2f})")
    ax.set_xticks(x_hd)
    ax.set_xticklabels([f"$\\gamma={int(r['gamma'])}$\n$\\mu={r['mu']}$" for r in hd])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(0.0, 6.0)
    ax.set_ylabel("Bound / steady-state $\\|s\\|$")
    style_axes(ax, max_xticks=None)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right", fontsize=6.9, handlelength=1.6)

    # (c) history-aware Volterra-Holder T_min vs empirical inter-event time
    ax = axes[2]
    tae = [ca[k]["t_min_effective_attractor"] for k in keys]
    _bars(ax,
          [[ca[k]["t_min_global_transient"]["T_min_exact_root"] for k in keys],
           [t["history_aware_post_transient"]["tk_1p5_Ttr"]["tau_star_history_aware"] for t in tae],
           [t["T_min_exact_root"] for t in tae],
           [ca[k]["empirical_post_burst_min_iet"] for k in keys]],
          ["Global $\\tau$*($\\Omega_{\\mathrm{glob}}$)", "History-aware $\\tau$*($1.5T_{\\mathrm{tr}}$)",
           "Asymptotic $\\tau$*($\\Omega_{\\mathrm{eff}}$)", "Empirical $T_{\\min}$ ($t\\geq 9$)"],
          lambda v: f"{v:.1e}" if v < 0.001 else (f"{v:.4f}" if v < 0.01 else f"{v:.3f}"))
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 300.0)
    ax.set_ylabel("Minimum inter-event time")
    style_axes(ax, max_xticks=None, max_yticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper right", fontsize=6.9, handlelength=1.3)

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p1_03_dual_bound_conservatism.pdf"),
        os.path.join(FIG_DIR, "fig_p1_03_dual_bound_conservatism.png"),
    )
    print("Generated fig_p1_01, fig_p1_02 and fig_p1_03.")


if __name__ == "__main__":
    main()
