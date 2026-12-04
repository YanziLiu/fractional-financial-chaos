"""Unified publication figure style for the manuscript.

Follows the figure specification of Nature research journals (research-figure-guide.nature.com)
and the line plots of open-access Nature / Nature Communications papers:

* sans-serif lettering (Arial / Helvetica) between 5 and 7 pt at printed size, black text;
* panel labels 8-pt bold, upright, lower-case (a, b, c ...) at the top-left corner of a panel;
* open "L" axes (left and bottom axis lines with outward tick marks), no gridlines, no boxes;
  two-dimensional maps keep a thin frame around the image;
* thin data lines (about 1 pt), small solid circular markers on sparse sweeps;
* the colour-blind-safe Wong / Okabe-Ito palette (Nat. Methods 8, 441, 2011);
* keys (legends) without a frame, black text, never over data.

A two-column figure is drawn 7.2 in (183 mm, Nature's double-column width) wide and placed at
0.95\\textwidth (about 6.3 in), i.e. at 0.875 scale, so the in-figure sizes below are the
printed Nature sizes divided by 0.875 (7 pt printed = 8 pt here, 5 pt printed = 5.7 pt here).
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.contour import ContourSet
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

# Wong / Okabe-Ito colour-blind-safe palette (the example palette of the Nature figure guide)
PAL_RED = "#D55E00"              # vermillion: the proposed method / key series
PAL_BLUE = "#0072B2"             # blue
PAL_GREEN = "#009E73"            # bluish green
PAL_ORANGE = "#E69F00"           # orange
PAL_CYAN = "#56B4E9"             # sky blue
PAL_MAGENTA = "#CC79A7"          # reddish purple
PAL_PURPLE = "#6A3D9A"           # deep purple (extra hue for a seventh series)
PAL_YELLOW = "#F0E442"
PAL_AMBER = PAL_ORANGE           # backward-compatible alias
PAL_OLIVE = "#999933"
PAL_FILL = "#CCE3F0"             # light tint of PAL_BLUE for shaded areas
PAL_BLUE_DARK = PAL_BLUE         # small scatter dots
PAL_BLACK = "#000000"
PAL_GRAY = "#7F7F7F"
PAL_DARK = "#000000"             # axis colour
NOTE_EDGE = "none"

# Printed-size figure geometry (inches); 7.2 in = 183 mm
FIG_W = 7.2
FIG_2x2 = (FIG_W, 5.3)
FIG_1x3 = (FIG_W, 2.75)

SCALE = 0.875                    # placed at 0.95\\textwidth
TAG_SIZE = 8.0 / SCALE           # 8-pt bold panel labels when printed
LABEL_SIZE = 7.0 / SCALE         # axis labels: 7 pt printed
TICK_SIZE = 6.5 / SCALE
NOTE_SIZE = 6.2 / SCALE
LEGEND_SIZE = 6.2 / SCALE
ANNOT_SIZE = 6.2 / SCALE
VALUE_SIZE = 5.6 / SCALE         # numbers printed on top of bars
MIN_TEXT = 5.0 / SCALE
MAX_TEXT = 7.0 / SCALE
LINE_W = 1.0 / SCALE * 0.95      # data lines, about 1 pt printed
AXIS_W = 0.6 / SCALE


def tint(color: str, amount: float = 0.35) -> str:
    """Light tint of a palette colour (amount of colour mixed into white), for area fills."""
    r, g, b = mpl.colors.to_rgb(color)
    return mpl.colors.to_hex((1 - amount + amount * r, 1 - amount + amount * g, 1 - amount + amount * b))


def sweep_line(ax, x, y, color, label=None, *, ls="-", marker="o", lw=None, ms=3.8, **kw):
    """A parameter sweep: thin solid line with small solid circles (white rim) at the samples."""
    return ax.plot(x, y, ls=ls, marker=marker, color=color, lw=LINE_W if lw is None else lw,
                   ms=ms, mec="white", mew=0.5, label=label, **kw)


def apply_plot_style() -> None:
    """Apply the unified rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.fallback": "stixsans",
        "font.size": LABEL_SIZE,
        "axes.titlesize": LABEL_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.labelweight": "normal",
        "axes.labelpad": 2.5,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "legend.title_fontsize": LEGEND_SIZE,
        "axes.edgecolor": PAL_DARK,
        "axes.linewidth": AXIS_W,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.top": False,
        "xtick.bottom": True,
        "xtick.direction": "out",
        "xtick.major.size": 3.2,
        "xtick.major.width": AXIS_W,
        "xtick.minor.size": 1.8,
        "xtick.minor.width": AXIS_W * 0.8,
        "xtick.major.pad": 2.5,
        "ytick.left": True,
        "ytick.right": False,
        "ytick.direction": "out",
        "ytick.major.size": 3.2,
        "ytick.major.width": AXIS_W,
        "ytick.minor.size": 1.8,
        "ytick.minor.width": AXIS_W * 0.8,
        "ytick.major.pad": 2.5,
        "legend.frameon": False,
        "legend.fancybox": False,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.4,
        "lines.linewidth": LINE_W,
        "lines.markersize": 3.8,
        "lines.solid_joinstyle": "round",
        "lines.solid_capstyle": "round",
        "lines.dash_joinstyle": "round",
        "patch.linewidth": 0.5,
        "errorbar.capsize": 2.0,
        "image.cmap": "jet",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def new_figure(nrows: int = 2, ncols: int = 2, figsize=None, *, w_pad=0.03, h_pad=0.04,
               wspace=0.06, hspace=0.06, **kwargs):
    """Create a constrained-layout figure (labels, legends and colour bars never collide)."""
    if figsize is None:
        figsize = FIG_2x2 if (nrows, ncols) == (2, 2) else (FIG_W, 2.75 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained", **kwargs)
    fig.get_layout_engine().set(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)
    return fig, axes


def split_panel(fig, ax, *, ratios=(1.0, 1.0), hspace=0.06):
    """Replace one panel by two stacked panels that share the x axis (top, bottom)."""
    ss = ax.get_subplotspec()
    ax.remove()
    gs = ss.subgridspec(2, 1, height_ratios=list(ratios), hspace=hspace)
    top = fig.add_subplot(gs[0])
    bottom = fig.add_subplot(gs[1], sharex=top)
    top.tick_params(axis="x", labelbottom=False)
    return top, bottom


def style_axes(
    ax: plt.Axes,
    *,
    grid_axis: str | None = None,
    max_xticks: int | None = 5,
    max_yticks: int | None = 5,
    is_3d: bool = False,
) -> None:
    """Open (left + bottom) axes with outward ticks, no grid; the final pass also fixes maps."""
    if is_3d:
        ax.tick_params(labelsize=TICK_SIZE * 0.95, pad=1.5)
        return
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(PAL_DARK)
        ax.spines[side].set_linewidth(AXIS_W)
    ax.tick_params(which="both", top=False, right=False, bottom=True, left=True,
                   direction="out", colors=PAL_DARK)
    ax.grid(False)
    if max_xticks is not None and ax.get_xscale() == "linear":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=max_xticks))
    if max_yticks is not None and ax.get_yscale() == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=max_yticks))


def style_dual_axis(
    ax_left: plt.Axes,
    ax_right: plt.Axes,
    color_left: str,
    color_right: str,
    *,
    max_yticks: int = 5,
    max_xticks: int | None = 5,
) -> None:
    """Two y axes: each axis title takes the colour of its curve; ticks and numbers stay black."""
    style_axes(ax_left, max_xticks=max_xticks, max_yticks=max_yticks)
    ax_left.yaxis.label.set_color(color_left)
    ax_left._keep_label_color = True
    for side in ("top", "bottom", "left"):
        ax_right.spines[side].set_visible(False)
    ax_right.spines["right"].set_visible(True)
    ax_right.spines["right"].set_color(PAL_DARK)
    ax_right.spines["right"].set_linewidth(AXIS_W)
    ax_right.tick_params(axis="y", which="both", left=False, right=True, direction="out",
                         colors=PAL_DARK)
    ax_right.yaxis.label.set_color(color_right)
    ax_right._keep_label_color = True
    ax_right.grid(False)
    if ax_right.get_yscale() == "linear":
        ax_right.yaxis.set_major_locator(MaxNLocator(nbins=max_yticks))


def style_legend(ax: plt.Axes, **kwargs) -> mpl.legend.Legend:
    """Frameless key with black text."""
    opts = dict(frameon=False, fontsize=LEGEND_SIZE)
    opts.update(kwargs)
    leg = ax.legend(**opts)
    if leg is not None:
        leg.set_zorder(30)
    return leg


def legend_above(ax: plt.Axes, handles=None, labels=None, *, ncol: int = 2, **kwargs):
    """Key in a row just above the panel, outside the data area."""
    opts = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, borderaxespad=0.15)
    opts.update(kwargs)
    if handles is not None:
        opts["handles"] = handles
        if labels is not None:
            opts["labels"] = labels
    return style_legend(ax, **opts)


def add_panel_tag(ax: plt.Axes, tag: str, **_ignored) -> None:
    """Nature panel label: 8-pt bold upright lower-case letter at the panel's top-left corner.

    The letter is positioned by ``finalize_line_style`` once the layout is known: flush with
    the left edge of the panel's y-axis label and the top edge of the panel (or of its key).
    """
    letter = tag.strip().strip("()")
    put = ax.text2D if getattr(ax, "name", "") == "3d" else ax.text
    t = put(0.0, 1.0, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=TAG_SIZE, fontweight="bold", color=PAL_BLACK, zorder=40)
    t._style_tag = True
    t.set_in_layout(False)


def add_corner_note(
    ax: plt.Axes,
    text: str,
    *,
    loc: str = "upper right",
    boxed: bool = False,
    fontsize: float = NOTE_SIZE,
    color: str = PAL_BLACK,
    x: float | None = None,
    y: float | None = None,
) -> None:
    """Small note inside an empty panel corner (plain text; ``boxed`` gives it a white ground)."""
    presets = {
        "upper left": (0.03, 0.96, "left", "top"),
        "upper right": (0.97, 0.96, "right", "top"),
        "lower left": (0.03, 0.04, "left", "bottom"),
        "lower right": (0.97, 0.04, "right", "bottom"),
        "upper center": (0.5, 0.96, "center", "top"),
    }
    px, py, ha, va = presets[loc]
    if x is not None:
        px = x
    if y is not None:
        py = y
    bbox = dict(facecolor="white", edgecolor="none", pad=1.5) if boxed else None
    ax.text(px, py, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
            color=color, bbox=bbox, zorder=35, linespacing=1.25)


def style_colorbar(cb: mpl.colorbar.Colorbar, label: str = "", *, nbins: int = 5) -> None:
    """Thin colour bar with outward ticks."""
    cb.outline.set_edgecolor(PAL_DARK)
    cb.outline.set_linewidth(AXIS_W * 0.8)
    cb.ax.tick_params(direction="out", length=2.5, width=AXIS_W * 0.8, labelsize=TICK_SIZE,
                      colors=PAL_DARK)
    cb.locator = MaxNLocator(nbins=nbins)
    cb.update_ticks()
    if label:
        cb.set_label(label, fontsize=LABEL_SIZE, color=PAL_BLACK, labelpad=3.0)


def _is_map(ax) -> bool:
    return bool(ax.images) or any(isinstance(c, (QuadMesh, ContourSet)) for c in ax.collections)


def _is_white(color) -> bool:
    try:
        return mpl.colors.to_hex(color).lower() == "#ffffff"
    except (ValueError, TypeError):
        return False


def _clamp_text_sizes(fig) -> None:
    for t in fig.findobj(Text):
        if getattr(t, "_style_tag", False) or not t.get_text():
            continue
        size = t.get_fontsize()
        if size > MAX_TEXT + 1e-6:
            t.set_fontsize(MAX_TEXT)
        elif size < MIN_TEXT - 1e-6:
            t.set_fontsize(MIN_TEXT)


def _place_tags(fig) -> None:
    tags = [(ax, t) for ax in fig.axes for t in ax.texts if getattr(t, "_style_tag", False)]
    if not tags:
        return
    for _, t in tags:
        t.set_visible(False)
    fig.canvas.draw()                      # run the constrained layout once ...
    if fig.get_layout_engine() is not None:
        fig.set_layout_engine("none")      # ... and freeze it, so the labels stay put
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, t in tags:
        bb = ax.get_tightbbox(renderer)
        x0, y1 = inv.transform((bb.x0, bb.y1))
        t.set_transform(fig.transFigure)
        t.set_position((x0, y1))
        t.set_ha("left")
        # with no y-axis title the tick labels reach the corner: put the letter just above it
        t.set_va("top" if ax.get_ylabel() else "bottom")
        t.set_visible(True)
        t.set_in_layout(True)              # include the label in the saved bounding box


_SWEEP_MARKERS = {"o", "s", "^", "v", "D", "d", "p", "h", "<", ">", "*"}


def _nature_markers(line) -> None:
    """Sampled sweeps: solid line with small solid circles (white rim); dense curves: no markers."""
    mk = line.get_marker()
    if mk not in _SWEEP_MARKERS:
        return
    n = len(line.get_xdata())
    if n > 40:
        line.set_marker("None")
        return
    if line.get_linestyle() not in ("None", "", " "):
        line.set_linestyle("-")
    line.set_marker("o")
    line.set_markersize(3.8)
    line.set_markeredgecolor("white")
    line.set_markeredgewidth(0.5)
    line.set_markerfacecolor(line.get_color())


def finalize_line_style(fig: plt.Figure) -> None:
    """Uniform finishing pass to the Nature figure specification.

    Open L-shaped axes with outward ticks (maps keep a thin frame), black text (only the
    two axis titles of a twin-axis panel carry their curve's colour), font sizes within the
    printed 5-7 pt range, frameless keys, and bold lower-case panel labels at the top left.
    """
    axes = list(fig.axes)
    for ax in axes:
        if getattr(ax, "name", "") == "3d" or not ax.axison or hasattr(ax, "_colorbar"):
            continue
        ax.grid(False, which="both")
        twin_right = (ax.yaxis.get_label_position() == "right"
                      and not ax.spines["left"].get_visible())
        has_twin = any(o is not ax and o.get_position().bounds == ax.get_position().bounds
                       and getattr(o, "name", "") != "3d" for o in axes)
        if _is_map(ax):
            for side in ("top", "right", "bottom", "left"):
                ax.spines[side].set_visible(True)
                ax.spines[side].set_linewidth(AXIS_W)
                ax.spines[side].set_color(PAL_DARK)
            ax.tick_params(which="both", direction="out", top=False, right=False,
                           bottom=True, left=True)
        elif twin_right:
            for side in ("top", "bottom", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["right"].set_visible(True)
            ax.tick_params(axis="y", which="both", direction="out", left=False, right=True)
            ax.tick_params(axis="x", which="both", top=False, bottom=False)
        else:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(True)
            ax.spines["bottom"].set_visible(True)
            ax.tick_params(which="both", direction="out", top=False, right=False,
                           bottom=True, left=True)
        for sp in ax.spines.values():
            sp.set_linewidth(AXIS_W)
        # black text everywhere (Nature: no coloured text), except white labels on maps and
        # the axis titles of a twin-axis pair
        ax.tick_params(axis="both", which="both", labelcolor=PAL_BLACK, colors=PAL_DARK)
        keep = getattr(ax, "_keep_label_color", False) or has_twin or twin_right
        if not keep:
            ax.yaxis.label.set_color(PAL_BLACK)
        ax.xaxis.label.set_color(PAL_BLACK)
        for t in ax.texts:
            if getattr(t, "_style_tag", False) or _is_white(t.get_color()):
                continue
            t.set_color(PAL_BLACK)
        if not _is_map(ax):
            for line in ax.get_lines():
                _nature_markers(line)
    sources = {ln.get_label(): ln for a in fig.axes for ln in a.get_lines()
               if not ln.get_label().startswith("_")}
    for leg in [a.get_legend() for a in fig.axes] + list(fig.legends):
        if leg is None:
            continue
        leg.set_frame_on(False)
        for txt in leg.get_texts():
            txt.set_color(PAL_BLACK)
        for h, txt in zip(leg.legend_handles, leg.get_texts()):
            if not isinstance(h, mpl.lines.Line2D):
                continue
            src = sources.get(txt.get_text())
            if src is None:
                _nature_markers(h)
                continue
            h.set_marker(src.get_marker())
            if h.get_linestyle() not in ("None", "", " "):
                h.set_linestyle(src.get_linestyle())
            h.set_markersize(src.get_markersize())
            h.set_markeredgecolor(src.get_markeredgecolor())
            h.set_markeredgewidth(src.get_markeredgewidth())
            h.set_markerfacecolor(src.get_markerfacecolor())
    _clamp_text_sizes(fig)
    _place_tags(fig)


def save_figure(fig: plt.Figure, pdf_path: str, png_path: str | None = None) -> None:
    """Apply the finishing pass, then save vector PDF (+ 300 dpi PNG)."""
    finalize_line_style(fig)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    if png_path is not None:
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
