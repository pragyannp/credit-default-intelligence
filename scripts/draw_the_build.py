"""The picture under "How it is built" in the README. python scripts/draw_the_build.py"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from credit_intelligence import plots
from credit_intelligence.plots import BLUE, FAINT, GOLD, GREEN, INK, PALE, RED, SOFT

WIDE, HIGH, STEP = 2.55, 1.15, 3.2
BOXES = [  # column, row, name, what it does, colour
    (0, 1, "Two CSV files", "307,511 applications\n1.67 million earlier ones", FAINT),
    (1, 1, "SQL in DuckDB", "58 answers for each person\nnothing protected", FAINT),
    (2, 1, "Search", "57 settings\nsuccessive halving", BLUE),
    (3, 1, "Forests and clocks", "three votes, calibrated\ntwo hazard processes", GREEN),
    (3, 0, "Desk", "yes, no, or a person looks\nand a letter with reasons", GOLD),
    (2, 0, "Evals", "13 before a release\n2 after it", RED),
    (1, 0, "Web service", "FastAPI, in a container\nrefuses protected answers", BLUE),
    (0, 0, "Alarms", "are the people the same?\nare the promises kept?", RED),
]


def main() -> None:
    plots.use()
    fig, ax = plt.subplots(figsize=(10.4, 3.75))
    ax.set(xlim=(-0.05, 3 * STEP + WIDE + 0.05), ylim=(-0.08, 3.03))
    ax.axis("off")
    middle = [(c * STEP + WIDE / 2, r * 1.8 + HIGH / 2) for c, r, *_ in BOXES]
    for (x, y), (_, _, name, does, color) in zip(middle, BOXES):
        corner = (x - WIDE / 2 + 0.08, y - HIGH / 2 + 0.08)
        shape = "round,pad=0.08,rounding_size=0.1"
        fill = PALE[color]
        ax.add_patch(FancyBboxPatch(corner, WIDE - 0.16, HIGH - 0.16, shape, fc=fill, ec=color, lw=1.5))
        ax.text(x, y + 0.3, name, ha="center", va="center", weight=700, size=14, color=INK)
        ax.text(x, y - 0.19, does, ha="center", va="center", size=11.4, color=INK, linespacing=1.3)
    for i, (x, y) in enumerate(middle):
        to = middle[(i + 1) % len(middle)]
        side = (to[0] > x) - (to[0] < x)
        up = (to[1] > y) - (to[1] < y)
        start = (x + side * (WIDE / 2 + 0.05), y + up * (HIGH / 2 + 0.05))
        end = (to[0] - side * (WIDE / 2 + 0.05), to[1] - up * (HIGH / 2 + 0.05))
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": SOFT, "lw": 1.4, "mutation_scale": 14})
    ax.text(middle[0][0] + 0.15, 1.475, "learn again", size=11.4, color=SOFT, va="center")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(plots.FIGURES / "37_how_it_is_built.png")


if __name__ == "__main__":
    main()
