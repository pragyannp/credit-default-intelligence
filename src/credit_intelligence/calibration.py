"""Does "8 in 100" mean 8 in 100? From a score to a probability that can be believed.

A good order of the people isn't enough here. The hazard process turns the PD into an intensity, the intensity into a price, and the price
into a yes or a no, so a PD that is one point too high is money. Four ways are compared on the tuning part, which no forest has learnt from:

    nothing    the forest's own probability
    Platt      one straight line between score and log-odds (a logistic regression with one question)
    isotonic   any staircase that never goes down. Free, but it makes steps, and people on one step get the same PD
    bent line  Platt's line, allowed to bend one standard deviation below and above the middle. This one is used

The choice is made by cross-validation inside the tuning part, and the exam only confirms it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from . import settings
from .forests import Line


def platt(v: np.ndarray, bad: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    m = LogisticRegression(C=1e6, max_iter=5000).fit(v[:, None], bad)
    return lambda u: m.predict_proba(u[:, None])[:, 1]


def isotonic(v: np.ndarray, bad: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(v, bad).predict


def bent(v: np.ndarray, bad: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    return Line().fit(v, bad)


WAYS = {"Platt": platt, "Isotonic": isotonic, "Bent line": bent}


def error(p: np.ndarray, bad: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: how far promised and real shares of defaults lie apart, on average over ten equal groups."""
    order = np.argsort(p, kind="stable")
    return float(sum(abs(p[i].mean() - bad[i].mean()) * len(i) for i in np.array_split(order, bins)) / len(p))


def curve(p: np.ndarray, bad: np.ndarray, bins: int = 15) -> pd.DataFrame:
    """The reliability curve, with the range that luck alone explains."""
    groups = [(p[i].mean(), bad[i].mean(), len(i)) for i in np.array_split(np.argsort(p, kind="stable"), bins)]
    out = pd.DataFrame(groups, columns=["promised", "came", "people"])
    wide = 1.96 * np.sqrt(out["came"] * (1 - out["came"]) / out["people"])
    return out.assign(low=out["came"] - wide, high=out["came"] + wide)


def judge(p: np.ndarray, bad: np.ndarray) -> dict[str, float]:
    return {
        "calibration error": error(p, bad),
        "log loss": log_loss(bad, np.clip(p, 1e-6, 1 - 1e-6)),
        "brier": brier_score_loss(bad, p),
        "mean promised": float(p.mean()),
        "came": float(bad.mean()),
    }


def compare(
    tune: np.ndarray, bad_tune: np.ndarray, exam: np.ndarray, bad_exam: np.ndarray, raw: np.ndarray | None = None
) -> pd.DataFrame:
    """`tune` and `exam` hold the score of the team, `raw` the forests' own average probability on the exam."""
    rows = [{"way": "Nothing", "cross-validated log loss": np.nan, **judge(raw, bad_exam)}] if raw is not None else []
    for name, way in WAYS.items():
        inside = np.empty(len(tune))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=settings.SEED).split(tune, bad_tune):
            inside[b] = way(tune[a], bad_tune[a])(tune[b])
        p = way(tune, bad_tune)(exam)
        rows.append(
            {
                "way": name,
                "cross-validated log loss": log_loss(bad_tune, np.clip(inside, 1e-6, 1 - 1e-6)),
                **judge(p, bad_exam),
                "different values": len(np.unique(p.round(9))),
            }
        )
    return pd.DataFrame(rows)
