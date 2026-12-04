"""Phase 2 figures (Figs. 1-4 of the manuscript) from results/exp02_phase2_*.

Style: src/plot_style.py (reference-manuscript standard: Times, bold labels,
boxed axes with inward ticks, no panel titles, legends never over data).
"""

from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import distance_transform_edt

from src.plot_style import (
    ANNOT_SIZE,
    PAL_BLACK,
    PAL_BLUE,
    PAL_BLUE_DARK,
    PAL_CYAN,
    PAL_DARK,
    PAL_GRAY,
    PAL_GREEN,
    PAL_MAGENTA,
    PAL_ORANGE,
    PAL_PURPLE,
    PAL_RED,
    add_corner_note,
    add_panel_tag,
    apply_plot_style,
    legend_above,
    new_figure,
    save_figure,
    split_panel,
    style_axes,
    style_dual_axis,
    style_legend,
    sweep_line,
    tint,
    PAL_CYAN as _SKY,
    PAL_YELLOW,
    AXIS_W,
    FIG_W,
    MIN_TEXT,
    style_colorbar,
)
from src.financial_dynamics import equilibrium_stability_summary

RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _label_region(ax, reg_map, code, text, extent, dx=0.0, dy=0.0, **kw):
    """Write a region name at the point of the region farthest from its boundary."""
    mask = reg_map == code
    if not mask.any():
        return
    dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    ny, nx = reg_map.shape
    x = extent[0] + (j + 0.5) * (extent[1] - extent[0]) / nx + dx
    y = extent[2] + (i + 0.5) * (extent[3] - extent[2]) / ny + dy
    opts = dict(ha="center", va="center", fontsize=8.0, color=PAL_BLACK, zorder=8)
    opts.update(kw)
    ax.text(x, y, text, **opts)


def _alpha_c_sys(a: float, b: float, c: float) -> float:
    """System Matignon threshold: the larger of alpha_c(E0) and alpha_c(E+-) (Theorem 1)."""
    return equilibrium_stability_summary(a, b, c, 0.85)["sys_alpha_c"]


def _style_3d(ax):
    """MATLAB-like 3-D box as in nonlinear-dynamics journals: white panes, light grid, small ticks."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor("#B0B0B0")
        axis._axinfo["grid"].update(color="#D9D9D9", linewidth=0.4)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.25)
        axis.line.set_linewidth(AXIS_W)
    ax.tick_params(axis="both", which="major", pad=0.0, labelsize=MIN_TEXT)


def _jet_regions(*fracs):
    return [matplotlib.colormaps["jet"](f) for f in fracs]


def plot_fig1_analytical(ana: dict, bc_npz):
    """Fig. 1: (b,c)-plane taxonomy; alpha_c^sys over (a,b) on the wall c=1 (3-D and 2-D views)
    with the closed-form re-entrant minimum; alpha_c^sys over (a,c) at b=0.1."""
    fig, axes = new_figure(2, 2, figsize=(FIG_W, 5.6))
    thm = ana["symbolic_proofs"]["sym_p2_6_closed_form_c1_reentrant_theorem"]
    b_re_max = thm["b_max_for_positive_a_star"]
    a_star = thm["canonical_b01_c1_a_star"]
    ac_min = thm["canonical_b01_c1_alpha_c_min"]
    wd = dict(color="white", ls=(0, (4, 2.5)), lw=1.3)

    # (a) exact (b, c)-plane classification: discrete jet regions, white dashed boundaries
    ax = axes[0, 0]
    b_vals = bc_npz["b_vals"]
    c_vals = bc_npz["c_vals"]
    reg_map = bc_npz["regime_map"]   # 0=R0, 1=R1, 2=R2a, 3=R2c, 4=R2b, 6=R4 (R3 is the line c=1)
    reg_cols = _jet_regions(0.36, 0.08, 0.22, 0.52, 0.66, 0.66, 0.86)
    cmap_reg = ListedColormap(reg_cols)
    norm_reg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], cmap_reg.N)
    extent = [b_vals[0], b_vals[-1], c_vals[0], c_vals[-1]]
    ax.imshow(reg_map, origin="lower", aspect="auto", extent=extent, cmap=cmap_reg,
              norm=norm_reg, interpolation="nearest")
    b_line = np.linspace(b_vals[0], b_vals[-1], 300)
    ax.plot(b_line, b_line, **wd)
    ax.plot(b_line, 1.0 / b_line, **wd)
    m_r2a = np.isfinite(bc_npz["b_r2a_curve"])
    ax.plot(bc_npz["b_r2a_curve"][m_r2a], bc_npz["c_r2a_curve"][m_r2a], **wd)
    m_r2b = np.isfinite(bc_npz["c_r2b_curve"])
    ax.plot(bc_npz["b_r2b_curve"][m_r2b], bc_npz["c_r2b_curve"][m_r2b], **wd)
    ax.plot([b_vals[0], b_re_max], [1.0, 1.0], color="white", lw=2.2, solid_capstyle="butt")
    ax.plot([b_re_max, 1.0], [1.0, 1.0], color="white", lw=1.3, ls=":")
    lab = dict(fontsize=8.0, fontweight="bold")
    for code, name, col in [(0, "R0", PAL_BLACK), (1, "R1", "white"), (2, "R2a", "white"),
                            (3, "R2c", PAL_BLACK), (6, "R4", "white")]:
        _label_region(ax, reg_map, code, name, extent, color=col, **lab)
    _label_region(ax, reg_map, 4, "R2b", extent, dx=0.03, color=PAL_BLACK, **lab)
    ax.text(0.60, 0.94, "R3 ($c=1$)", fontsize=ANNOT_SIZE, color="white", ha="center", va="top")
    ax.text(1.24, 1.47, "$c=b$", fontsize=ANNOT_SIZE, ha="center", va="center", rotation=38,
            color="white")
    ax.text(0.50, 2.36, "$bc=1$", fontsize=ANNOT_SIZE, ha="left", va="center", color="white")
    ax.scatter([0.10], [1.00], s=26, c="white", edgecolors=PAL_BLACK, lw=0.8, zorder=9)
    ax.annotate("Chen (2008)", xy=(0.10, 1.00), xytext=(0.13, 0.78), fontsize=ANNOT_SIZE,
                color="white", ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax.set_xlim(b_vals[0], b_vals[-1])
    ax.set_ylim(c_vals[0], c_vals[-1])
    ax.set_xlabel("Investment cost $b$")
    ax.set_ylabel("Demand elasticity $c$")
    style_axes(ax)
    add_panel_tag(ax, "(a)")

    # (b) alpha_c^sys over (a, b) on the wall c = 1 with the closed-form curves of Theorem 2
    ax = axes[0, 1]
    a_g = np.linspace(0.0013, 10.0, 241)          # offset: avoid landing exactly on a = a_pf
    b_g = np.linspace(0.06, 0.80, 223)
    AC = np.array([[_alpha_c_sys(av, bv, 1.0) for av in a_g] for bv in b_g])
    im = ax.imshow(AC, origin="lower", aspect="auto", extent=[0.0, a_g[-1], b_g[0], b_g[-1]],
                   cmap="jet", vmin=0.75, vmax=1.0, interpolation="bilinear")
    b_cur = np.linspace(0.06, b_re_max, 200)
    a_cur = 1.0 / b_cur - 1.0 - 0.5 * np.sqrt(b_cur)                 # a*(b), Eq. (c1_reent)
    keep = a_cur <= 10.0
    a_line = np.linspace(0.0, 10.0, 300)
    ax.plot(a_line, 1.0 / (1.0 + a_line), **wd)                         # a = a_pf(b)
    ax.plot(a_cur[keep], b_cur[keep], color="white", lw=1.0, ls=":")     # a*(b)
    ax.axhline(b_re_max, **wd)
    ax.scatter([a_star], [0.1], s=22, c="white", edgecolors=PAL_BLACK, lw=0.7, zorder=9)
    ax.annotate(f"$a$*$\\,={a_star:.2f}$, $\\alpha_c^{{\\min}}={ac_min:.3f}$", xy=(a_star, 0.1),
                xytext=(9.7, 0.235), fontsize=ANNOT_SIZE, color="white", ha="right", va="bottom",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.text(9.7, 0.55, "$E_0$ stable ($a>a_{\\mathrm{pf}}$)", color="white", fontsize=ANNOT_SIZE,
            ha="right", va="center")
    ax.text(0.35, 0.16, "$E_\\pm$ branch", color=PAL_BLACK, fontsize=ANNOT_SIZE, ha="left")
    ax.text(9.7, b_re_max + 0.012, f"$b_{{\\max}}={b_re_max:.4f}$", color="white",
            fontsize=ANNOT_SIZE, ha="right", va="bottom")
    ax.annotate("$a$*($b$)", xy=(2.05, 0.30), xytext=(3.0, 0.40), color="white",
                fontsize=ANNOT_SIZE, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.set_xlim(0.0, a_g[-1])
    ax.set_ylim(b_g[0], b_g[-1])
    ax.set_xlabel("Saving amount $a$ ($c=1$)")
    ax.set_ylabel("Investment cost $b$")
    style_axes(ax)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06, aspect=22)
    style_colorbar(cb, "$\\alpha_c^{\\mathrm{sys}}$", nbins=5)
    add_panel_tag(ax, "(b)")

    # (c, d) alpha_c^sys over (a, c) at b = 0.1, crossing R4 | R3a | R2b | R2c: 3-D and 2-D views
    c_g = np.linspace(0.50, 2.20, 171)
    a_g2 = np.linspace(0.0013, 10.5, 211)
    AC2 = np.array([[_alpha_c_sys(av, 0.1, cv) for av in a_g2] for cv in c_g])
    norm2 = matplotlib.colors.Normalize(vmin=0.5, vmax=1.0)
    A2, C2 = np.meshgrid(a_g2, c_g)
    ss = axes[1, 0].get_subplotspec()
    axes[1, 0].remove()
    ax3 = fig.add_subplot(ss, projection="3d", computed_zorder=False)
    ax3.plot_surface(A2, C2, AC2, facecolors=matplotlib.colormaps["jet"](norm2(AC2)),
                     rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                     rasterized=True, zorder=1)
    ac_wall = np.array([_alpha_c_sys(av, 0.1, 1.0) for av in a_g2])
    ax3.plot(a_g2, np.ones_like(a_g2), ac_wall + 0.01, color="white", lw=1.1, ls=(0, (4, 2.5)),
             zorder=5)
    ax3.set_xlim(0, 10.5)
    ax3.set_ylim(c_g[0], c_g[-1])
    ax3.set_zlim(0.0, 1.0)
    ax3.set_xticks([0, 2.5, 5, 7.5, 10])
    ax3.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax3.set_zticks([0, 0.5, 1.0])
    ax3.view_init(elev=28, azim=-130)
    ax3.set_xlabel("Saving amount $a$", labelpad=-6)
    ax3.set_ylabel("Demand elasticity $c$", labelpad=-6)
    ax3.zaxis.set_rotate_label(False)
    ax3.set_zlabel("$\\alpha_c^{\\mathrm{sys}}$", labelpad=-4, rotation=90)
    _style_3d(ax3)
    ax3.set_box_aspect((1.25, 1.0, 0.66), zoom=1.05)
    add_panel_tag(ax3, "(c)")

    ax = axes[1, 1]
    im2 = ax.imshow(AC2, origin="lower", aspect="auto", extent=[0.0, a_g2[-1], c_g[0], c_g[-1]],
                    cmap="jet", norm=norm2, interpolation="bilinear")
    ax.axhline(1.0, **wd)
    c_b = float(np.interp(0.1, bc_npz["b_r2b_curve"][m_r2b], bc_npz["c_r2b_curve"][m_r2b]))
    ax.axhline(c_b, **wd)
    c_line = np.linspace(c_g[0], c_g[-1], 300)
    ax.plot(10.0 - 1.0 / c_line, c_line, **wd)                          # a = a_pf(c)
    for txt, y in [("R4", 0.75), ("R2b", 0.5 * (1.0 + c_b)), ("R2c", 0.5 * (c_b + c_g[-1]))]:
        ax.text(3.0, y, txt, color="white", fontsize=8.0, fontweight="bold", ha="center",
                va="center")
    ax.text(3.0, 1.0 + 0.03, "R3a ($c=1$)", color="white", fontsize=ANNOT_SIZE, ha="center",
            va="bottom")
    ax.annotate("$a=a_{\\mathrm{pf}}(c)$", xy=(10.0 - 1.0 / 1.75, 1.75), xytext=(7.6, 1.9),
                color="white", fontsize=ANNOT_SIZE, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.set_xlim(0.0, a_g2[-1])
    ax.set_ylim(c_g[0], c_g[-1])
    ax.set_xlabel("Saving amount $a$ ($b=0.1$)")
    ax.set_ylabel("Demand elasticity $c$")
    style_axes(ax)
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, fraction=0.06, aspect=22, extend="min")
    style_colorbar(cb2, "$\\alpha_c^{\\mathrm{sys}}$", nbins=5)
    add_panel_tag(ax, "(d)")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p2_01_analytical_bc_plane_and_reentrance.pdf"),
        os.path.join(FIG_DIR, "fig_p2_01_analytical_bc_plane_and_reentrance.png"),
    )


def _mark_values(ax, xs, *, labels=None, y=None, side="left", color=None):
    """Nonlinear-dynamics journal style: red dashed vertical lines at representative parameter values, each with
    an arrow label."""
    color = color or PAL_RED
    for k, xv in enumerate(xs):
        ax.axvline(xv, color=color, ls=(0, (4, 2.5)), lw=0.9, zorder=4)
        if labels is None:
            continue
        dx = -0.06 if side == "left" else 0.06
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        ax.annotate(labels[k], xy=(xv, y[k]), xytext=(xv + dx * span * (1 if side == "right" else 1),
                    y[k]), fontsize=ANNOT_SIZE, color=PAL_BLACK, va="center",
                    ha="right" if side == "left" else "left",
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.7))


def plot_fig2_bifurcation_and_2d(num: dict, num_npz):
    """Fig. 2: bifurcation diagram and Lyapunov spectrum vs a, bifurcation diagram vs alpha,
    (a, alpha) regime map locating the swept parameter ranges."""
    fig, axes = new_figure(2, 2)
    marks = [3.0, 8.6, 9.0]

    # (a) bifurcation diagram vs a at alpha = 0.85
    ax = axes[0, 0]
    ax.scatter(num_npz["bif_a"], num_npz["bif_a_xmax"], s=1.2, c=PAL_BLUE, edgecolors="none",
               rasterized=True)
    ax.set_xlim(-0.1, 9.6)
    ax.set_ylim(-0.55, 2.95)
    _mark_values(ax, marks[:2], labels=["$a=3.0$", "$a=8.6$"], y=[2.75, 2.05], side="left")
    _mark_values(ax, marks[2:])
    ax.annotate("$a_{\\mathrm{pf}}=9.0$", xy=(9.0, 2.75), xytext=(8.0, 2.75), fontsize=ANNOT_SIZE,
                ha="right", va="center", arrowprops=dict(arrowstyle="->", color=PAL_RED, lw=0.7))
    ax.set_xlabel("Saving amount $a$ ($\\alpha=0.85$)")
    ax.set_ylabel("Local maxima $x_{\\max}$")
    style_axes(ax)
    add_panel_tag(ax, "(a)")

    # (b) Lyapunov exponent spectrum vs a
    ax = axes[0, 1]
    rows_a = [r for r in num["scan_1d_a"] if r.get("bounded")]
    a_v = np.array([r["a"] for r in rows_a])
    les = np.array([r["lyapunov_exponents"] for r in rows_a])
    ax.axhline(0.0, color=PAL_BLACK, lw=0.6, ls=":")
    for k, (col, name) in enumerate([(PAL_BLUE, "$\\lambda_1$"), (PAL_RED, "$\\lambda_2$"),
                                     (PAL_GREEN, "$\\lambda_3$")]):
        ax.plot(a_v, les[:, k], "-", color=col, lw=1.1, label=name)
    ax.set_xlim(-0.1, 9.6)
    ax.set_ylim(-0.075, 0.2)
    _mark_values(ax, marks)
    ax.set_xlabel("Saving amount $a$ ($\\alpha=0.85$)")
    ax.set_ylabel("Lyapunov exponents")
    style_axes(ax)
    style_legend(ax, loc="upper center", ncol=3, bbox_to_anchor=(0.63, 1.02), handlelength=1.4,
                 columnspacing=1.0)
    add_panel_tag(ax, "(b)")

    # (c) bifurcation diagram vs alpha at a = 3
    ax = axes[1, 0]
    ax.scatter(num_npz["bif_al"], num_npz["bif_al_xmax"], s=1.4, c=PAL_BLUE, edgecolors="none",
               rasterized=True)
    ax.set_xlim(0.67, 1.01)
    ax.set_ylim(-1.0, 2.95)
    _mark_values(ax, [0.8436], labels=["$\\alpha_c=0.8436$"], y=[2.72], side="right")
    ax.axvline(2.35 / 3.0, color=PAL_GRAY, ls="-.", lw=0.8)
    ax.annotate("Chen (2008): $2.35/3$", xy=(2.35 / 3.0, 2.3), xytext=(2.35 / 3.0 - 0.012, 2.3),
                fontsize=ANNOT_SIZE, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color=PAL_GRAY, lw=0.7))
    ax.set_xlabel("Fractional order $\\alpha$ ($a=3.0$)")
    ax.set_ylabel("Local maxima $x_{\\max}$")
    style_axes(ax)
    add_panel_tag(ax, "(c)")

    # (d) (a, alpha) regime map, exact Matignon curve and the swept ranges of (a)-(c)
    ax = axes[1, 1]
    pa = num_npz["pd_a_vals"]
    pal = num_npz["pd_alpha_vals"]
    preg = num_npz["pd_regime"]          # 0 E0, 1 E+-, 2 S-asymp. periodic, 3 chaos, 4 transitional
    jet = matplotlib.colormaps["jet"]
    pd_cols = [jet(0.08), jet(0.28), jet(0.52), jet(0.90), jet(0.68)]
    cmap_pd = ListedColormap(pd_cols)
    norm_pd = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_pd.N)
    da = 0.5 * (pa[1] - pa[0])
    dal = 0.5 * (pal[1] - pal[0])
    ax.imshow(preg, origin="lower", aspect="auto",
              extent=[pa[0] - da, pa[-1] + da, pal[0] - dal, pal[-1] + dal],
              cmap=cmap_pd, norm=norm_pd, interpolation="nearest")
    a_fine = np.concatenate([np.linspace(0.0, 8.9, 200), np.linspace(8.9, 8.9999, 120)])
    ac_fine = np.empty_like(a_fine)
    for i, av in enumerate(a_fine):
        s_val = 1.0 - 0.1 * av - 0.1
        roots = np.roots([1.0, 0.1, 2.0 * s_val, 2.0 * s_val])
        ac_fine[i] = min(1.0, (2.0 / math.pi) * float(np.min(np.abs(np.angle(roots)))))
    ax.plot(a_fine, ac_fine, color="white", lw=1.4, ls=(0, (4, 2.5)))
    ax.axvline(9.0, color="white", ls=(0, (4, 2.5)), lw=1.0)
    # swept ranges: alpha = 0.85 for (a)-(b), a = 3.0 for (c)
    ax.plot([pa[0] - da, pa[-1] + da], [0.85, 0.85], color=PAL_BLACK, lw=1.3)
    ax.plot([3.0, 3.0], [pal[0] - dal, pal[-1] + dal], color=PAL_BLACK, lw=1.3)
    ax.annotate("(a), (b)", xy=(1.3, 0.85), xytext=(1.3, 0.795), fontsize=ANNOT_SIZE,
                color="white", ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.annotate("(c)", xy=(3.0, 0.97), xytext=(1.6, 0.97), fontsize=ANNOT_SIZE, color="white",
                ha="center", va="center", arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.text(0.9, 0.945, "Chaos", color="white", fontsize=8.0, fontweight="bold", ha="center")
    ax.text(1.9, 0.745, "$E_\\pm$", color="white", fontsize=8.0, fontweight="bold", ha="center")
    ax.annotate("$\\alpha_c(a)$", xy=(6.0, float(np.interp(6.0, a_fine, ac_fine))), xytext=(6.0, 0.752),
                color="white", fontsize=ANNOT_SIZE, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="white", lw=0.7))
    ax.set_xlim(pa[0] - da, pa[-1] + da)
    ax.set_ylim(pal[0] - dal, pal[-1] + dal)
    ax.set_xlabel("Saving amount $a$")
    ax.set_ylabel("Fractional order $\\alpha$")
    style_axes(ax)
    handles_pd = [
        Patch(fc=pd_cols[0], ec="none", label="$E_0$"),
        Patch(fc=pd_cols[1], ec="none", label="$E_\\pm$"),
        Patch(fc=pd_cols[2], ec="none", label="Asymp. periodic"),
        Patch(fc=pd_cols[4], ec="none", label="Transitional"),
        Patch(fc=pd_cols[3], ec="none", label="Chaos"),
    ]
    legend_above(ax, handles=handles_pd, ncol=5, handlelength=1.0, columnspacing=0.8,
                 handletextpad=0.4)
    add_panel_tag(ax, "(d)")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p2_02_bifurcation_lyapunov_and_2d_phase.pdf"),
        os.path.join(FIG_DIR, "fig_p2_02_bifurcation_lyapunov_and_2d_phase.png"),
    )


def plot_fig3_attractors_and_basins(num: dict, num_npz):
    """Fig. 3: phase portraits, Poincare sections, R2b basins, long-horizon transients."""
    fig, axes = new_figure(2, 2)

    # (a) phase portraits in (x, y)
    ax = axes[0, 0]
    Xp = num_npz["att_periodic_window_X"]
    Xc1 = num_npz["att_chaos_a3_al085_X"]
    Xc2 = num_npz["att_chaos_a3_al095_X"]
    ax.plot(Xc2[:, 0], Xc2[:, 1], lw=0.45, color=PAL_GREEN, label="Chaos, $\\alpha=0.95$")
    ax.plot(Xc1[:, 0], Xc1[:, 1], lw=0.45, color=PAL_BLUE, label="Chaos, $\\alpha=0.85$")
    ax.plot(Xp[:, 0], Xp[:, 1] - 5.6, lw=1.3, color=PAL_RED,
            label="Periodic, $a=8.6$ ($y-5.6$)")
    ax.scatter([0.7746, -0.7746], [4.0, 4.0], s=26, c=PAL_BLACK, marker="x", lw=1.2, zorder=6,
               label="$E_\\pm$ ($a=3.0$)")
    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(2.25, 6.95)
    ax.set_xlabel("Interest rate $x$")
    ax.set_ylabel("Investment demand $y$")
    style_axes(ax)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="upper right", ncol=2, columnspacing=0.7, handlelength=1.6)

    # (b) Poincare sections on y = a + 1/c (upward crossings)
    ax = axes[0, 1]
    pp = num_npz["att_periodic_window_poinc"]
    pc1 = num_npz["att_chaos_a3_al085_poinc"]
    pc2 = num_npz["att_chaos_a3_al095_poinc"]
    if len(pc2) > 0:
        ax.scatter(pc2[:, 0], pc2[:, 2], s=12, c=PAL_RED, edgecolors="none",
                   label=f"Chaos, $\\alpha=0.95$ ($n={len(pc2)}$)")
    if len(pc1) > 0:
        ax.scatter(pc1[:, 0], pc1[:, 2], s=14, c=PAL_BLUE, marker="^", edgecolors="none",
                   label=f"Chaos, $\\alpha=0.85$ ($n={len(pc1)}$)")
    if len(pp) > 0:
        ax.scatter(pp[:, 0], pp[:, 2], s=26, c=PAL_GREEN, edgecolors=PAL_BLACK, lw=0.5, zorder=6,
                   label=f"Periodic, $a=8.6$ ($n={len(pp)}$)")
    ax.set_xlim(-0.62, 0.78)
    ax.set_ylim(-0.7, 1.12)
    ax.set_xlabel("Section coordinate $x$")
    ax.set_ylabel("Section coordinate $z$")
    style_axes(ax)
    add_panel_tag(ax, "(b)")
    style_legend(ax, loc="upper right")

    # (c) basin slice (x0, y0) in Region R2b
    ax = axes[1, 0]
    if "r2b_basin_map" in num_npz:
        bx = num_npz["r2b_basin_x0"]
        by = num_npz["r2b_basin_y0"]
        bmap = num_npz["r2b_basin_map"]
        mapped = np.where(bmap == -1, 0, np.where(bmap == 1, 2, np.where(bmap == 0, 1, 3)))
        b_cols = [tint(PAL_ORANGE, 0.60), "#EBEBEB", tint(PAL_BLUE, 0.55), tint(PAL_RED, 0.60)]
        cmap_b = ListedColormap(b_cols)
        norm_b = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_b.N)
        ax.imshow(mapped, origin="lower", aspect="auto", extent=[bx[0], bx[-1], by[0], by[-1]],
                  cmap=cmap_b, norm=norm_b, interpolation="nearest")
        x_ep = math.sqrt(1.0 - 0.02 - 0.1 / 1.2)
        y_ep = 0.2 + 1.0 / 1.2
        ax.scatter([x_ep, -x_ep], [y_ep, y_ep], s=34, c="white", edgecolors=PAL_BLACK, lw=1.0, zorder=6)
        ax.set_xlabel("Initial interest rate $x_0$ ($z_0=0$)")
        ax.set_ylabel("Initial investment $y_0$")
        style_axes(ax)
        add_panel_tag(ax, "(c)", boxed=True)
        handles_b = [
            Patch(fc=b_cols[2], ec=PAL_DARK, lw=0.5, label="Basin of $E_+$"),
            Patch(fc=b_cols[0], ec=PAL_DARK, lw=0.5, label="Basin of $E_-$"),
            Patch(fc=b_cols[3], ec=PAL_DARK, lw=0.5, label="Coexisting chaos"),
            Patch(fc="#E6E6E6", ec=PAL_DARK, lw=0.5, label="Separatrix / slow decay"),
        ]
        legend_above(ax, handles=handles_b, ncol=2, handlelength=1.5)

    # (d) long-horizon (T=450) transient chaos vs sustained chaos
    ax = axes[1, 1]
    if "trans_a2_al85_t" in num_npz:
        ax.plot(num_npz["trans_a2_al85_t"], num_npz["trans_a2_al85_x"], lw=0.7, color=PAL_BLUE,
                label="$a=0.2$, $\\alpha=0.85$ (transient $\\to E_-$)")
    if "trans_a30_al83_t" in num_npz:
        ax.plot(num_npz["trans_a30_al83_t"], num_npz["trans_a30_al83_x"] - 3.2, lw=0.7,
                color=PAL_ORANGE, label="$a=3.0$, $\\alpha=0.83<\\alpha_c$ ($-3.2$)")
    if "trans_a30_al85_t" in num_npz:
        ax.plot(num_npz["trans_a30_al85_t"], num_npz["trans_a30_al85_x"] + 3.2, lw=0.6,
                color=PAL_RED, label="$a=3.0$, $\\alpha=0.85$ (sustained, $+3.2$)")
    ax.set_xlim(0.0, 450.0)
    ax.set_ylim(-3.4, 9.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("State $x(t)$ (offset)")
    style_axes(ax)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p2_03_attractors_poincare_and_basins.pdf"),
        os.path.join(FIG_DIR, "fig_p2_03_attractors_poincare_and_basins.png"),
    )


def plot_fig4_reliability_audit(num: dict):
    """Fig. 4: 0-1 stride audit, dt/horizon convergence, PECE vs GL, GL memory truncation."""
    fig, axes = new_figure(2, 2)
    rel = num["numerical_reliability_audit"]
    att = num["benchmark_attractors_and_01_stride"]

    # (a) 0-1 test stride sensitivity
    ax = axes[0, 0]
    strides = [1, 4, 10, 20, 40]
    x_s = np.arange(len(strides))
    for key, col, mk, lbl in [
        ("chaos_a3_al095", PAL_RED, "o-", "Chaos ($\\alpha=0.95$)"),
        ("chaos_a3_al085", PAL_BLUE, "s-", "Chaos ($\\alpha=0.85$)"),
        ("periodic_window", PAL_GREEN, "^--", "Periodic ($a=8.6$)"),
        ("stable_Epm", PAL_GRAY, "d:", "Stable $E_+$ ($a=0.5$)"),
    ]:
        vals = [att[key]["k01_stride_sensitivity"][f"stride_{s}"] for s in strides]
        ax.plot(x_s, vals, mk, color=col, lw=1.3, ms=4.0, label=lbl)
    ax.axhline(0.65, color=PAL_GRAY, ls="--", lw=0.8)
    ax.text(0.05, 0.68, "threshold 0.65", fontsize=ANNOT_SIZE, va="bottom", ha="left")
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"$\\times{s}$" for s in strides])
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(-0.2, 1.12)
    ax.set_xlabel("Subsampling stride ($\\Delta t=0.015$)")
    ax.set_ylabel("0–1 test $K_c$")
    style_axes(ax, max_xticks=None)
    add_panel_tag(ax, "(a)")
    style_legend(ax, loc="center left", bbox_to_anchor=(0.0, 0.46))

    # (b) step-size and horizon convergence of the Lyapunov exponents
    ax = axes[0, 1]
    dt_rows = rel["step_size_convergence_a3_al090"]
    dts = [r["dt"] for r in dt_rows]
    lles = [r["lle"] for r in dt_rows]
    le3s = [r["lyapunov_exponents"][2] for r in dt_rows]
    ax.plot(dts, lles, "o-", color=PAL_RED, lw=1.3, ms=4.0, label="$\\lambda_1$ vs. $\\Delta t$")
    ax.plot(dts, le3s, "s--", color=PAL_BLUE, lw=1.3, ms=3.8, label="$\\lambda_3$ vs. $\\Delta t$ ($T=120$)")
    ax.axhline(0.0, color=PAL_BLACK, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(dts)
    ax.set_xticklabels([f"{d:g}" for d in dts])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(max(dts) * 1.25, min(dts) / 1.25)
    ax.set_ylim(-0.10, 0.25)
    ax.set_xlabel("Step size $\\Delta t$ (refined rightwards)")
    ax.set_ylabel("Caputo LE ($a=3.0$, $\\alpha=0.90$)")
    style_axes(ax, max_xticks=None)
    add_panel_tag(ax, "(b)")
    h_rows = rel["horizon_convergence_a3_al090"]
    h_txt = "Horizon ($\\Delta t=0.02$):\n" + "\n".join(
        f"$T={int(r['t_eval'])}$: $\\lambda_1={r['lle']:+.4f}$, $\\lambda_3={r['lyapunov_exponents'][2]:+.4f}$"
        for r in h_rows
    )
    add_corner_note(ax, h_txt, loc="upper left", boxed=True, x=0.11, y=0.965, fontsize=6.9)
    style_legend(ax, loc="upper right")

    # (c) independent PECE vs full-history GL cross-check
    ax = axes[1, 0]
    pg = rel["pece_vs_full_gl_crosscheck"]
    x_pg = np.arange(len(pg))
    w = 0.36
    amp_p = [r["pece_amp_x"] for r in pg]
    amp_g = [r["gl_amp_x"] for r in pg]
    ax.bar(x_pg - w / 2, amp_p, w, color=PAL_BLUE, edgecolor=PAL_DARK, lw=0.5,
           label="PECE ($O(\\Delta t^{1+\\alpha})$)")
    ax.bar(x_pg + w / 2, amp_g, w, color=PAL_ORANGE, edgecolor=PAL_DARK, lw=0.5,
           label="Full-history GL ($O(\\Delta t)$)")
    short_c = ["$a=0.5$\n$\\alpha=0.85$", "$a=3.0$\n$\\alpha=0.80$", "$a=3.0$\n$\\alpha=0.85$",
               "$a=3.0$\n$\\alpha=0.90$", "$a=4.5$\n$\\alpha=0.85$", "$a=9.3$\n$\\alpha=0.85$"]
    ax.set_xticks(x_pg)
    ax.set_xticklabels(short_c, fontsize=7.6)
    ax.set_xlim(-0.6, len(pg) - 0.4)
    ax.set_ylim(0.0, 6.6)
    ax.set_ylabel("Tail span ptp($x$)")
    style_axes(ax, max_xticks=None)
    ax.tick_params(axis="x", top=False)
    add_panel_tag(ax, "(c)")
    style_legend(ax, loc="upper right")

    # (d) short-memory GL truncation audit
    ax = axes[1, 1]
    sm = rel["short_memory_gl_truncation_audit"]
    sm_sub = [r for r in sm if abs(r["alpha"] - 0.80) < 1e-4]
    sm_ch = [r for r in sm if abs(r["alpha"] - 0.88) < 1e-4]
    lbls = [f"{r['T_mem_sec']}" if r["T_mem_sec"] != "Full" else "Full" for r in sm_sub]
    x_sm = np.arange(len(lbls))
    ax.plot(x_sm, [r["amp_x"] for r in sm_sub], "o-", color=PAL_BLUE, lw=1.3, ms=4.2,
            label="$\\alpha=0.80<\\alpha_c$ (sub-Matignon)")
    ax.plot(x_sm, [r["amp_x"] for r in sm_ch], "s-", color=PAL_RED, lw=1.3, ms=4.2,
            label="$\\alpha=0.88>\\alpha_c$ (chaotic)")
    ax.set_xticks(x_sm)
    ax.set_xticklabels(lbls)
    ax.set_xlim(-0.25, len(lbls) - 0.75)
    ax.set_ylim(-0.3, 5.4)
    ax.set_xlabel("GL memory horizon $T_{\\mathrm{mem}}$ ($\\Delta t=0.02$)")
    ax.set_ylabel("Tail span ptp($x$)")
    style_axes(ax, max_xticks=None)
    add_panel_tag(ax, "(d)")
    style_legend(ax, loc="upper right")

    save_figure(
        fig,
        os.path.join(FIG_DIR, "fig_p2_04_solver_and_short_memory_reliability.pdf"),
        os.path.join(FIG_DIR, "fig_p2_04_solver_and_short_memory_reliability.png"),
    )


def main():
    apply_plot_style()
    with open(os.path.join(RES_DIR, "exp02_phase2_analytical.json"), "r", encoding="utf-8") as f:
        ana = json.load(f)
    bc_npz = np.load(os.path.join(RES_DIR, "exp02_phase2_bc_plane.npz"))
    with open(os.path.join(RES_DIR, "exp02_phase2_numerical.json"), "r", encoding="utf-8") as f:
        num = json.load(f)
    num_npz = np.load(os.path.join(RES_DIR, "exp02_phase2_numerical_arrays.npz"))

    plot_fig1_analytical(ana, bc_npz)
    plot_fig2_bifurcation_and_2d(num, num_npz)
    plot_fig3_attractors_and_basins(num, num_npz)
    plot_fig4_reliability_audit(num)
    print("Generated fig_p2_01 .. fig_p2_04.")


if __name__ == "__main__":
    main()
