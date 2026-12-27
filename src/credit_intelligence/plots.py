"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patheffects import withStroke
from scipy.ndimage import gaussian_filter, zoom

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#d5ddff", "#9aa6f0", "#6474e5", "#3a45a0", "#24244a"])
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update(
        {
            "font.family": "Archivo",
            "font.size": 11,
            "mathtext.fontset": "cm",
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "axes.edgecolor": FAINT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "axes.titlesize": 11.5,
            "axes.titleweight": 600,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "legend.labelcolor": INK,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "figure.constrained_layout.use": False,
        }
    )


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def forest(ax, effects, colours=None, show=None) -> None:
    """Estimates as dots with their 95% ranges, one line each. An effect has a name, an estimate, a low and a high."""
    show = show or (lambda e: f"{e.estimate:+.2f}")
    for i, e in enumerate(effects):
        p, c = len(effects) - 1 - i, colours[i] if colours else BLUE
        ax.plot([e.low, e.high], [p, p], color=c, lw=2)
        ax.plot(e.estimate, p, "o", ms=9, color=c, mec="white", mew=1.6)
        ax.annotate(
            show(e),
            (e.high, p),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            fontweight=600,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )
    ax.axvline(0, color=FAINT, lw=1)
    ax.set_yticks(range(len(effects))[::-1], [e.name for e in effects])
    ax.set_ylim(-0.6, len(effects) - 0.4)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    bare(ax, x=True)


def by_target(ax, good, bad, bins, unit: float = 1.0) -> None:
    """Two outlines on one axis: how an answer is spread among those who paid and those who had difficulties. Both have the same area."""
    for v, c, name in ((good, BLUE, "paid on time"), (bad, RED, "had difficulties")):
        h, e = np.histogram(np.asarray(v, float) / unit, bins=np.asarray(bins) / unit)
        ax.stairs(100 * h / max(len(v), 1), e, color=c, lw=2, fill=False, label=name)
        ax.stairs(100 * h / max(len(v), 1), e, color=PALE[c], fill=True, alpha=0.35, lw=0)
    bare(ax, y=True)


def rates(ax, table, name: str, usual: float, colour=BLUE, show_people: bool = True) -> None:
    """Default rates of groups as dots with their 95% ranges, and the usual rate as a thin line. The table has the columns `name`, people and bad."""
    t = table.sort_values("bad")
    for i, (_, r) in enumerate(t.iterrows()):
        wide = 1.96 * np.sqrt(max(r["bad"] * (1 - r["bad"]), 1e-9) / r["people"])
        ax.plot([100 * (r["bad"] - wide), 100 * (r["bad"] + wide)], [i, i], color=colour, lw=2)
        ax.plot(100 * r["bad"], i, "o", ms=8, color=colour, mec="white", mew=1.4)
    ax.axvline(100 * usual, color=FAINT, lw=1, zorder=0)
    ax.set_yticks(range(len(t)), [f"{v}  ({n:,.0f})" if show_people else v for v, n in zip(t[name], t["people"])])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10.5)
    ax.set_ylim(-0.7, len(t) - 0.3)
    bare(ax, x=True)


def heat(
    ax,
    table,
    show: str = "{:.0f}",
    low: float | None = None,
    high: float | None = None,
    colours=BLUES,
    size: float = 10,
) -> None:
    """A table whose cells are darker where the number is larger."""
    v = np.asarray(table, float)
    low, high = np.nanmin(v) if low is None else low, np.nanmax(v) if high is None else high
    colours = mpl.colormaps[colours] if isinstance(colours, str) else colours
    ax.imshow(v, cmap=colours, vmin=low, vmax=high, aspect="auto")
    dark = lambda x: np.dot(colours((x - low) / (high - low + 1e-12))[:3], (0.3, 0.59, 0.11)) < 0.55
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if show and not np.isnan(v[i, j]):
                ax.text(
                    j,
                    i,
                    show.format(v[i, j]),
                    ha="center",
                    va="center",
                    fontsize=size,
                    color="white" if dark(v[i, j]) else INK,
                )
    ax.set_xticks(range(v.shape[1]), table.columns)
    ax.set_yticks(range(v.shape[0]), table.index)
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)


# Risk as an evening sky: blue is safer than usual, cream is the usual risk, red is riskier. The turning point always has a meaning
DUSK = LinearSegmentedColormap.from_list(
    "dusk", ["#2b3482", "#5a6adf", "#aab4f4", "#fff6dc", "#f7bd86", "#e06a50", "#8a2c3b"]
)


def dusk(usual: float, low: float, high: float) -> TwoSlopeNorm:
    return TwoSlopeNorm(usual, min(low, usual * 0.99), max(high, usual * 1.01))


def tinted(ax, x: np.ndarray, y: np.ndarray, norm, width: float = 1.0, alpha: float = 1.0) -> None:
    """A line that takes the colour of its own height."""
    points = np.column_stack([x, y])
    parts = LineCollection(
        np.stack([points[:-1], points[1:]], axis=1), cmap=DUSK, norm=norm, lw=width, alpha=alpha, capstyle="round"
    )
    parts.set_array((y[:-1] + y[1:]) / 2)
    ax.add_collection(parts)
    ax.autoscale_view()


def contour_map(
    ax,
    table,
    norm,
    lines: list[float],
    empty: float = 0.02,
    names: tuple[str, str] = ("", ""),
    border: bool = True,
    size: float = 9.5,
) -> None:
    """Risk in % over two answers. Thin lines join places of equal risk, dots veil the places where hardly anybody lives, white rings show where
    most people live, and the thick line is where half of the people would hear a no. Between the computed places it is drawn softly."""
    grid = lambda c, soft=0.6: zoom(
        gaussian_filter(table.pivot(index="second", columns="first", values=c).to_numpy(float), soft, mode="nearest"),
        8,
        order=1,
    )
    risk, people = 100 * grid("pd"), grid("people", 0.8)
    x = np.linspace(table["first"].min(), table["first"].max(), risk.shape[1])
    y = np.linspace(table["second"].min(), table["second"].max(), risk.shape[0])
    ax.contourf(
        x,
        y,
        risk,
        levels=np.linspace(min(norm.vmin, risk.min()), max(norm.vmax, risk.max()), 240),
        cmap=DUSK,
        norm=norm,
        extend="both",
    )
    marks = ax.contour(
        x, y, risk, levels=[v for v in lines if risk.min() < v < risk.max()], colors=INK, linewidths=0.9, alpha=0.75
    )
    halo = [withStroke(linewidth=3, foreground="#ffffffcc")]
    for word in ax.clabel(marks, fmt="%g%%", fontsize=size, inline_spacing=8, colors=INK):
        word.set_path_effects(halo)
    ax.contour(x, y, people, levels=[0.25, 0.6], colors="white", linewidths=2.2, linestyles=[(0, (1, 1.8))])
    with mpl.rc_context({"hatch.color": "#ffffff", "hatch.linewidth": 1.1}):
        ax.contourf(x, y, people, levels=[-1, empty], colors=["#ffffff66"], hatches=["...."])
    if border and table["yes"].notna().all():
        ax.contour(x, y, grid("yes"), levels=[0.5], colors=INK, linewidths=3.2)
    ax.set(xlabel=names[0], ylabel=names[1])
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)


DIVERGING = LinearSegmentedColormap.from_list("diverging", [RED, "#ffffff", BLUE])
FORESTS = {"Random forest": GREEN, "XGBoost": BLUE, "CatBoost": GOLD, "Three forests": INK}
VERDICTS = {"yes": GREEN, "a person looks": GOLD, "no": RED}
