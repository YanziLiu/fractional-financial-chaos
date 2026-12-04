"""Phase 3 figures (Fig. 5 and Fig. S3) from results/exp03_phase3_economics.json and
results/exp03_phase3_arrays.npz.

Style: src/plot_style.py (reference-manuscript standard).
Outputs:
  - figures/fig_p3_01_structural_and_accelerator_audit.{pdf,png}
  - figures/fig_p3_02_memory_gph_scarring_and_sync_app.{pdf,png}
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")

from src.plot_style import (
    ANNOT_SIZE,
    PAL_BLACK,
    PAL_BLUE,
    PAL_GRAY,
    PAL_GREEN,
    PAL_MAGENTA,
    PAL_ORANGE,
    PAL_PURPLE,
    PAL_RED,
    add_panel_tag,
    apply_plot_style,
    new_figure,
    save_figure,
    split_panel,
    style_axes,
    style_dual_axis,
    style_legend,
    sweep_line,
    legend_above,
)

RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_fig1_structural_and_accelerator(res: dict, arr):
    """Fig. 5: structural counterfactuals and financial-accelerator tipping."""
    fig, axes = new_figure(2, 2)

    # (a, b) bifurcation diagrams (local maxima of x) of the structural counterfactuals at the
    # canonical chaotic slice; fine scans from exp03_phase3_bifurcation_scans.py
    bif = np.load(os.path.join(RES_DIR, "exp03_phase3_bifurcation_scans.npz"))
    dash = (0, (4, 2.5))

    ax = axes[0, 0]
    ax.scatter(bif["beta_par"], bif["beta_xmax"], s=1.3, c=PAL_BLUE, edgecolors="none",
               rasterized=True, label="Unshifted")
    ax.scatter(bif["beta_eq_par"], bif["beta_eq_xmax"], s=1.3, c=PAL_RED, edgecolors="none",
               rasterized=True, label="$E_+$-preserving")
    ax.set_xlim(-0.01, 0.61)
    ax.set_ylim(-3.6, 3.3)
    for xv, lbl, yv in [(0.17, "$\\beta_{\\mathrm{lin}}\\approx 0.17$", 2.55),
                        (0.27, "$\\beta_{\\mathrm{lin}}\\approx 0.27$", 3.0)]:
        ax.axvline(xv, color=PAL_BLACK, ls=dash, lw=0.8)
        ax.annotate(lbl, xy=(xv, yv), xytext=(0.31, yv), fontsize=ANNOT_SIZE, ha="left",
                    va="center", arrowprops=dict(arrowstyle="->", color=PAL_BLACK, lw=0.6))
    ax.set_xlabel("Linear financing weight $\\beta_{\\mathrm{lin}}$")
    ax.set_ylabel("Local maxima $x_{\\max}$")
    style_axes(ax)
    style_legend(ax, loc="upper right", bbox_to_anchor=(1.0, 0.78), markerscale=5.0,
                 handletextpad=0.2)
    add_panel_tag(ax, "(a)")

    ax = axes[0, 1]
    ax.scatter(bif["kappa_par"], bif["kappa_xmax"], s=1.3, c=PAL_BLUE, edgecolors="none",
               rasterized=True)
    ax.set_xlim(-0.01, 0.81)
    ax.set_ylim(-1.1, 3.3)
    ax.axvline(0.07, color=PAL_BLACK, ls=dash, lw=0.8)
    ax.annotate("$\\kappa_{\\mathrm{PC}}\\approx 0.07$", xy=(0.07, 3.0), xytext=(0.12, 3.0),
                fontsize=ANNOT_SIZE, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=PAL_BLACK, lw=0.6))
    ax.set_xlabel("Phillips-curve slope $\\kappa_{\\mathrm{PC}}$ ($0$: Ma–Chen)")
    ax.set_ylabel("Local maxima $x_{\\max}$")
    style_axes(ax)
    add_panel_tag(ax, "(b)")

    # (c) nonlinear shock amplification ratio
    ax = axes[1, 0]
    exp2 = res["exp2_financial_accelerator_tipping"]
    style_map = {
        "R3_stable_a02_c10_al085": ("o-", PAL_BLUE, "R3 stable ($a=0.2$, $c=1.0$, $\\alpha=0.85$)"),
        "R2b_multistable_a02_c12_al0893": ("s-", PAL_RED, "R2b ($a=0.2$, $c=1.2$, $\\alpha=0.893$)"),
        "R3_chaotic_a30_c10_al085": ("^--", PAL_ORANGE, "R3 chaotic ($a=3.0$, $c=1.0$, $\\alpha=0.85$)"),
    }
    for k, (mk, col, lbl) in style_map.items():
        rows = exp2[k]["rows"]
        ax.plot([r["shock_amp"] for r in rows], [r["amplification_ratio"] for r in rows], mk, color=col,
                lw=1.3, ms=4.0, label=lbl)
    ax.axhline(1.0, color=PAL_GRAY, ls="--", lw=0.8, label="Linear 1:1 baseline")
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.47)
    ax.set_ylim(0.7, 900.0)
    ax.set_xlabel("Shock magnitude $\\|\\Delta_0\\|$")
    ax.set_ylabel("Amplification $\\max\\|\\Delta X\\|/\\|\\Delta_0\\|$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper right")

    # (d) R2b tipping trajectories
    ax = axes[1, 1]
    for tag, col, lw, lbl in [
        ("r2b_shock_15", PAL_BLUE, 1.2, "$\\|\\Delta_0\\|=0.15$ (recovers to $E_+$)"),
        ("r2b_shock_65", PAL_GREEN, 1.0, "$\\|\\Delta_0\\|=0.65$ (intermediate)"),
        ("r2b_shock_140", PAL_RED, 0.8, "$\\|\\Delta_0\\|=1.40$ (tips to chaos)"),
    ]:
        if f"{tag}_t" in arr:
            ax.plot(arr[f"{tag}_t"], arr[f"{tag}_x"], color=col, lw=lw, label=lbl)
    ax.set_xlim(0.0, float(arr["r2b_shock_15_t"][-1]))
    ax.set_ylim(-2.9, 4.7)
    ax.set_xlabel("Time $t$ (R2b: $a=0.2$, $c=1.2$, $\\alpha=0.893$)")
    ax.set_ylabel("Interest rate $x(t)$")
    style_axes(ax)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p3_01_structural_and_accelerator_audit.pdf"),
        os.path.join(FIG_DIR, "fig_p3_01_structural_and_accelerator_audit.png"),
    )


def plot_fig2_memory_scarring_gph_and_sync(res: dict, arr):
    """Fig. S3: fractional scarring, GPH d-hat vs Caputo alpha, event-triggered tracking trade-off."""
    fig, axes = new_figure(2, 2)

    # (a) post-shock normalized deviation (algebraic vs exponential recovery)
    ax = axes[0, 0]
    for tag_n, col, lbl in [(65, PAL_RED, "$\\alpha=0.65$"), (78, PAL_ORANGE, "$\\alpha=0.78$"),
                            (90, PAL_BLUE, "$\\alpha=0.90$"), (100, PAL_BLACK, "$\\alpha=1.00$ (exponential)")]:
        k_t, k_d = f"scar_al{tag_n}_t", f"scar_al{tag_n}_dev"
        if k_t in arr:
            ax.plot(arr[k_t], np.maximum(arr[k_d], 1e-6), color=col, lw=1.3, label=lbl)
    ax.axhline(0.10, color=PAL_GRAY, ls="--", lw=0.9, label="90% recovery level")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 60.0)
    ax.set_xlim(0.0, 120.0)
    ax.set_xlabel("Post-shock time $t$ (stable $E_0$, $a=9.5$)")
    ax.set_ylabel("Deviation $\\|X(t)-E_0\\|/\\|\\Delta_0\\|$")
    style_axes(ax, max_yticks=None)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.6)

    # (b) recovery time t90 and cumulative loss vs alpha
    ax = axes[0, 1]
    srows = res["exp3_scarring_recovery"]
    als = [r["alpha"] for r in srows]
    l1 = ax.plot(als, [r["t_90_recovery"] for r in srows], "o-", color=PAL_RED, lw=1.3, ms=4.0,
                 label="Recovery time $t_{90}$")
    ax.set_xlabel("Fractional order $\\alpha$")
    ax.set_ylabel("Recovery horizon $t_{90}$")
    ax.set_ylim(10.0, 170.0)
    ax2 = ax.twinx()
    l2 = ax2.plot(als, [r["cum_norm_loss"] for r in srows], "s--", color=PAL_BLUE, lw=1.3, ms=3.8,
                  label="Cumulative loss $\\int\\|X-E_0\\|/\\|\\Delta_0\\|\\,dt$")
    ax2.set_ylim(5.0, 52.0)
    ax2.set_ylabel("Cumulative normalized loss")
    style_dual_axis(ax, ax2, PAL_RED, PAL_BLUE)
    add_panel_tag(ax, "(b)")
    lines = l1 + l2
    style_legend(ax, handles=lines, labels=[ln.get_label() for ln in lines], loc="upper right")

    # (c) GPH d-hat vs true Caputo alpha
    ax = axes[1, 0]
    g4 = res["exp4_gph_vs_caputo_audit"]
    al_g = [r["alpha"] for r in g4["undamped_caputo_integrator"]]
    ax.plot(al_g, al_g, "--", color=PAL_BLACK, lw=1.0, label="$d=\\alpha$ (theory)")
    ax.plot(al_g, [1.0 - x for x in al_g], ":", color=PAL_BLACK, lw=1.0, label="$d=1-\\alpha$ (heuristic)")
    ax.errorbar(al_g, [r["gph_d_mean_p55"] for r in g4["undamped_caputo_integrator"]],
                yerr=[r["gph_d_std_p55"] for r in g4["undamped_caputo_integrator"]],
                fmt="o-", color=PAL_RED, lw=1.3, ms=4.0, capsize=2.5, label="Undamped ($\\lambda=0$)")
    ax.errorbar(al_g, [r["gph_d_mean_p55"] for r in g4["damped_caputo_relaxation"]],
                yerr=[r["gph_d_std_p55"] for r in g4["damped_caputo_relaxation"]],
                fmt="s-", color=PAL_BLUE, lw=1.3, ms=3.8, capsize=2.5, label="Damped ($\\lambda=1$)")
    ax.plot(al_g, [r["gph_d_mean_p55"] for r in g4["noisy_stable_financial_E0"]], "^--", color=PAL_GREEN,
            lw=1.2, ms=4.0, label="Noisy stable $E_0$")
    ch = g4["deterministic_chaotic_financial"]
    ax.plot([r["alpha"] for r in ch], [r["gph_d_p55"] for r in ch], "D-", color=PAL_PURPLE, lw=1.3, ms=3.6,
            label="Chaotic ($a=3.0$)")
    ax.axhline(0.0, color=PAL_GRAY, lw=0.7)
    ax.set_xlim(0.62, 1.03)
    ax.set_ylim(-0.08, 1.65)
    ax.set_xlabel("True Caputo order $\\alpha$")
    ax.set_ylabel("GPH $\\hat{d}$ ($m=n^{0.55}$)")
    style_axes(ax)
    add_panel_tag(ax, "(c)")
    hh, ll = ax.get_legend_handles_labels()
    order = [ll.index(x) for x in ["$d=\\alpha$ (theory)", "$d=1-\\alpha$ (heuristic)", "Undamped ($\\lambda=0$)",
                                   "Damped ($\\lambda=1$)", "Noisy stable $E_0$", "Chaotic ($a=3.0$)"]]
    style_legend(ax, handles=[hh[i] for i in order], labels=[ll[i] for i in order], loc="upper right",
                 ncol=2, columnspacing=0.7, handlelength=1.6)

    # (d) event-triggered deadband tracking trade-off
    ax = axes[1, 1]
    e5 = res["exp5_sync_application_pareto"]
    dyn = [r for r in e5 if r["mode"] == "V1_dynamic_eu"]
    cont = [r for r in e5 if r["mode"] != "V1_dynamic_eu"][0]
    dus = [r["delta_u"] for r in dyn]
    l1 = ax.plot(dus, [r["n_triggers"] for r in dyn], "o-", color=PAL_BLUE, lw=1.3, ms=4.0,
                 label="Actuator updates ($T=15$)")
    ax.set_xlabel("Deadband $\\delta_u$")
    ax.set_ylabel(f"Updates (continuous: {cont['n_triggers']})")
    ax.set_xlim(-0.01, 0.53)
    ax.set_ylim(78.0, 132.0)
    ax2 = ax.twinx()
    l2 = ax2.plot(dus, [r["ss_rmse_e"] for r in dyn], "s--", color=PAL_RED, lw=1.3, ms=3.8,
                  label="Tracking RMSE $\\|e\\|$")
    l3 = [ax2.axhline(cont["ss_rmse_e"], color=PAL_RED, ls=":", lw=0.9,
                      label=f"Continuous ZOH RMSE ({cont['ss_rmse_e']:.4f})")]
    ax2.set_ylim(0.0205, 0.0335)
    ax2.set_ylabel("Tracking RMSE $\\|e\\|$")
    style_dual_axis(ax, ax2, PAL_BLUE, PAL_RED)
    add_panel_tag(ax, "(d)")
    lines = l1 + l2 + l3
    style_legend(ax, handles=lines, labels=[ln.get_label() for ln in lines], loc="upper center",
                 bbox_to_anchor=(0.5, 0.99))

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p3_02_memory_gph_scarring_and_sync_app.pdf"),
        os.path.join(FIG_DIR, "fig_p3_02_memory_gph_scarring_and_sync_app.png"),
    )


def main():
    apply_plot_style()
    with open(os.path.join(RES_DIR, "exp03_phase3_economics.json"), "r", encoding="utf-8") as f:
        res = json.load(f)
    arr = np.load(os.path.join(RES_DIR, "exp03_phase3_arrays.npz"))
    plot_fig1_structural_and_accelerator(res, arr)
    plot_fig2_memory_scarring_gph_and_sync(res, arr)
    print("Generated fig_p3_01 and fig_p3_02.")


if __name__ == "__main__":
    main()
