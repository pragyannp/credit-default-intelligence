"""When to stop trusting the model. Three questions, each with a size of the alarm that is known in advance.

PSI       do the people at the door still look like those the model learnt from?   below 0.10 fine, above 0.25 stop
defaults  did as many defaults come as were promised? The surprise is measured in standard deviations of a fair game
clock     is the early-end hazard still a martingale? This one could be tested on real dates, half-year by half-year
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import hazard


def psi(before: np.ndarray, now: np.ndarray, bins: int = 10) -> float:
    """Population stability index: how far two groups of people have moved apart in one answer. Missing answers are a bin of their own."""
    edges = np.unique(np.nanquantile(before, np.linspace(0, 1, bins + 1)[1:-1]))
    share = lambda v: (
        (
            np.bincount(
                np.where(np.isnan(v), len(edges) + 1, np.searchsorted(edges, v, side="right")), minlength=len(edges) + 2
            )
            + 0.5
        )
        / (len(v) + 0.5 * (len(edges) + 2))
    )
    a, b = share(np.asarray(before, float)), share(np.asarray(now, float))
    return float(((b - a) * np.log(b / a)).sum())


def surprise(pd_: np.ndarray, bad: np.ndarray) -> float:
    """Defaults that came minus defaults expected, in standard deviations of what luck alone brings."""
    return float((bad - pd_).sum() / np.sqrt((pd_ * (1 - pd_)).sum()))


def verdict(z: float) -> str:
    return "trust" if abs(z) < 1.96 else "set the level again" if abs(z) < 5 else "learn again"


def ageing(loans: pd.DataFrame, seen_until: float = 36.0, step: float = 6.0, rounds: int = 200) -> pd.DataFrame:
    """A clock that knew only the loan-months older than `seen_until` months, wound up once and then left alone. How long does it stay right?

    Next to it stands one that learns again before every half-year. Everything is counted in months before today, and the dates are real.
    """

    def between(newest: float, oldest: float) -> tuple[pd.DataFrame, np.ndarray]:
        x, ends = hazard.loan_months(loans)
        m = (x["ago"] >= newest) & (x["ago"] < oldest)
        return x[m.to_numpy()], ends[m.to_numpy()]

    def learn(newest: float) -> hazard.EarlyEnd:
        x, ends = between(newest, 200)
        return hazard.EarlyEnd(rounds).fit_months(x, ends)

    old, rows = learn(seen_until), []
    for start in np.arange(seen_until, 0, -step):
        x, ends = between(start - step, start)
        for name, clock in (("wound up once", old), ("learns again every half-year", learn(start))):
            h = clock.months_hazard(x)
            z = (ends.sum() - h.sum()) / np.sqrt((h * (1 - h)).sum())
            rows.append(
                {
                    "months ago": f"{start:.0f} to {start - step:.0f}",
                    "clock": name,
                    "ended": float(ends.sum()),
                    "expected": float(h.sum()),
                    "ratio": float(ends.sum() / h.sum()),
                    "z": float(z),
                }
            )
    return pd.DataFrame(rows)
