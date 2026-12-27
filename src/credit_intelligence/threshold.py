"""Where does a yes become a no? The calibration of the threshold.

A calibrated model says how likely it is that things go wrong, and it still doesn't say what to do about it. For that one needs a cut. Libraries
quietly take one half, which here would mean a yes for nearly everybody. The better question is what a mistake costs. If a loan is worth G when
all goes well and costs L when it doesn't, it is worth giving as long as

    (1 - p) G - p L >= 0,    that is    p <= p* = G / (G + L)

Everything happens in this order, so that the exam stays an exam:

    1. The tuning part shows what every cut between 1% and 60% would have earned, with what really happened to these people.
    2. The best cut is chosen there, next to the usual candidates: one half, the KS cut, the best F2, and the p* of the average loan.
    3. The exam looks at each of them once.
    4. The desk doesn't take the average loan but computes a p* for each one (desk.limit). At this border a loan should be worth nothing, and
       that can be tested: loans just inside should earn a little, and loans just outside should lose. I had expected these limits to differ
       a lot. They hardly do, since at one and the same interest a longer loan earns more and also has more time to go wrong.

The average loan is the wrong one to ask for p*. The decision is made at the border, and whoever stands there is also riskier in the years after,
so that even a good loan brings less. Hence the p* of the loans at the border lies below the one of the average loan.

A cut of its own for each group of people would repair many a fairness table within a minute. It isn't done here, since it would treat people
differently because of who they are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, roc_curve

from . import fair, imbalance, settings
from .value import Valuation, balance, survival

CUTS = np.round(np.concatenate([np.arange(0.01, 0.3, 0.005), np.arange(0.3, 0.601, 0.02)]), 3)
BORDER = (0, 0.25, 0.5, 0.7, 0.85, 1, 1.15, 1.4, 2, 3, np.inf)  # chance over limit: below 1 the desk says yes


def two_ends(v: Valuation, pd_: np.ndarray, loans: pd.DataFrame, early: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What each loan is worth if the difficulties come within the window, and if they don't. Weighted with the chance of each, the two add up
    to the value of the loan (value.flows). The second may still hold a default, but a later one, since the clock doesn't stop after a year."""
    n = loans["planned"].to_numpy(int)
    longest = max(int(n.max()), settings.WINDOW)
    e = np.zeros((len(n), longest))
    e[:, : early.shape[1]] = early[:, :longest]
    b = balance(loans["credit"], loans["instalment"], loans["rate"], longest)
    k = np.arange(1, longest + 1)
    runs = k[None, :] <= n[:, None]
    here = (
        np.cumprod(np.column_stack([np.ones(len(n)), 1 - e]), axis=1)[:, :-1] * runs * (1 + v.funding) ** (-k / 12)
    )  # not paid back yet, in today's money
    comes = np.cumsum(here * (loans["instalment"].to_numpy(float)[:, None] + e * b[:, 1:]), axis=1)
    before = np.column_stack([np.zeros(len(n)), comes[:, :-1]])
    credit = loans["credit"].to_numpy(float)[:, None]
    ends_in = before + here * (1 - v.loss) * b[:, :-1] - credit  # worth of a loan whose default clock rings in month k
    q = survival(pd_, longest, v.weather)
    rings, w = q[:, :-1] - q[:, 1:], settings.WINDOW
    soon = (rings[:, :w] * ends_in[:, :w]).sum(axis=1) / np.maximum(1 - q[:, w], 1e-12)
    later = (rings[:, w:] * ends_in[:, w:]).sum(axis=1) + q[:, -1] * (comes[:, -1] - credit[:, 0])
    return soon, later / np.maximum(q[:, w], 1e-12)


def two_sides(soon: np.ndarray, later: np.ndarray, credit: np.ndarray) -> tuple[float, float]:
    """What an average loan brings when all goes well, and what it costs when it doesn't. Per 100 lent."""
    return float(100 * later.sum() / credit.sum()), float(-100 * soon.sum() / credit.sum())


def star(soon: np.ndarray, later: np.ndarray) -> float:
    """p* of the average loan: gain over gain plus loss."""
    return float(later.sum() / (later.sum() - soon.sum()))


def curve(
    pd_: np.ndarray, bad: np.ndarray, soon: np.ndarray, later: np.ndarray, credit: np.ndarray, young: np.ndarray
) -> pd.DataFrame:
    """Every cut, with what the model promises for it and with what really came. All money is per 100 that were asked for."""
    came, promised = np.where(bad == 1, soon, later), pd_ * soon + (1 - pd_) * later
    rows = []
    for c in CUTS:
        yes = pd_ <= c
        rows.append(
            _line(yes, bad, young)
            | {
                "cut": c,
                "promised": 100 * promised[yes].sum() / credit.sum(),
                "came": 100 * came[yes].sum() / credit.sum(),
            }
        )
    return pd.DataFrame(rows)[
        ["cut", "approved", "bad among approved", "caught", "f2", "promised", "came", "under 30 to others"]
    ]


def _line(yes: np.ndarray, bad: np.ndarray, young: np.ndarray) -> dict[str, float]:
    enough = yes[young].any() and yes[~young].any()
    return {
        "approved": yes.mean(),
        "bad among approved": bad[yes].mean() if yes.any() else np.nan,
        "caught": (~yes)[bad == 1].mean(),
        "f2": fbeta_score(bad, ~yes, beta=2, zero_division=0),
        "under 30 to others": fair.ratio(yes, young, ~young) if enough else np.nan,
    }


def candidates(
    pd_: np.ndarray, bad: np.ndarray, soon: np.ndarray, later: np.ndarray, by_cut: pd.DataFrame
) -> dict[str, float]:
    """The usual ways to a cut. All of them look only at the people they are given, and those are the tuning part."""
    false, true, at = roc_curve(bad, pd_)
    return {
        "One half": 0.5,
        "Best F2": imbalance.best_f2(pd_, bad),
        "KS: ranks furthest apart": float(at[np.argmax(true - false)]),
        "p* of the average loan": star(soon, later),
        "Highest value": float(by_cut.loc[by_cut["came"].idxmax(), "cut"]),
    }


def how_sure(pd_: np.ndarray, worth: np.ndarray, times: int) -> np.ndarray:
    """The best cut again and again, on people drawn with replacement. If it jumps about, nobody should trust its second digit."""
    rng, place = np.random.default_rng(settings.SEED), np.searchsorted(CUTS, pd_, side="left")
    out = np.empty(times)
    for t in range(times):
        i = rng.integers(0, len(pd_), len(pd_))
        out[t] = CUTS[np.cumsum(np.bincount(place[i], worth[i], len(CUTS) + 1))[: len(CUTS)].argmax()]
    return out


def gain(a: np.ndarray, b: np.ndarray, worth: np.ndarray, credit: np.ndarray, times: int) -> list[float]:
    """What rule b earns more than rule a per 100 asked for, with its 95% range. Both see the same people in every repetition."""
    rng, more = np.random.default_rng(settings.SEED), worth * (b.astype(float) - a.astype(float))
    luck = [100 * more[i].sum() / credit[i].sum() for i in (rng.integers(0, len(a), len(a)) for _ in range(times))]
    return [float(100 * more.sum() / credit.sum()), *np.quantile(luck, [0.025, 0.975]).tolist()]


def border(
    pd_: np.ndarray,
    limit: np.ndarray,
    bad: np.ndarray,
    soon: np.ndarray,
    later: np.ndarray,
    credit: np.ndarray,
    times: int,
) -> pd.DataFrame:
    """Loans sorted by their chance over their own limit. Just at 1 they should be worth nothing: that is the test of the threshold."""
    came, promised, place = (
        np.where(bad == 1, soon, later),
        pd_ * soon + (1 - pd_) * later,
        np.digitize(pd_ / limit, BORDER) - 1,
    )
    rng, rows = np.random.default_rng(settings.SEED), []
    for j in range(len(BORDER) - 1):
        m = np.flatnonzero(place == j)
        if len(m) < 30:
            continue
        luck = [100 * came[i].sum() / credit[i].sum() for i in (rng.choice(m, len(m)) for _ in range(times))]
        rows.append(
            {
                "from": BORDER[j],
                "to": BORDER[j + 1] if np.isfinite(BORDER[j + 1]) else None,  # the last group has no end
                "people": len(m),
                "chance over limit": float(np.median(pd_[m] / limit[m])),
                "promised": 100 * promised[m].sum() / credit[m].sum(),
                "came": 100 * came[m].sum() / credit[m].sum(),
                "low": np.quantile(luck, 0.025),
                "high": np.quantile(luck, 0.975),
            }
        )
    return pd.DataFrame(rows)


def rule(
    name: str,
    yes: np.ndarray,
    cut: float | None,
    bad: np.ndarray,
    soon: np.ndarray,
    later: np.ndarray,
    credit: np.ndarray,
    young: np.ndarray,
) -> dict[str, object]:
    return {
        "rule": name,
        "cut": cut,
        **_line(yes, bad, young),
        "came": 100 * np.where(bad == 1, soon, later)[yes].sum() / credit.sum(),
    }
