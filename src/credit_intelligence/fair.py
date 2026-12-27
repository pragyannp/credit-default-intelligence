"""Fairness: built into the training, measured on the exam, and looked for behind harmless questions.

Leaving a column out isn't enough. The other questions remember it, so the model has to be told while it learns.

The idea comes from "FairXGBoost: Fairness-aware Classification in XGBoost" (Ravichandran, Khurana, Venkatesh and Edakunni, 2020, arXiv
2009.01442): add to the usual loss a second one, which pulls the prediction towards s, where s is the good outcome (0) for the group that
is approved less often and 1 for everybody else:

    loss = CE(y, p) + mu CE(s, p)       gradient  (1 + mu) p - y - mu s        hessian  (1 + mu) p (1 - p)

In the paper the printed gradient doesn't belong to the printed loss: the sign of the mu term is turned around, and used like that the gap
grows. I follow the loss, so I worked the gradient out again, and found a shorter way to say the same thing. With the soft label
t = (y + mu s) / (1 + mu)  the gradient is  (1 + mu) (p - t):  fair boosting is ordinary boosting on labels that have been moved a little.
Therefore any learner can do it, and here all three forests do.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .forests import sigmoid


def soft_labels(bad: np.ndarray, favoured: np.ndarray, mu: float) -> np.ndarray:
    """`favoured` is 0 for the group that is approved less often, and 1 for everybody else."""
    return (bad + mu * favoured) / (1 + mu)


def objective(favoured: np.ndarray, mu: float, sign: int = 1) -> Callable:
    """The same thing as a custom objective of XGBoost, to check the short way. sign = -1 is the gradient as the paper prints it."""

    def of(f: np.ndarray, d) -> tuple[np.ndarray, np.ndarray]:
        p, y = sigmoid(f), d.get_label()
        return p - y + sign * mu * (p - favoured), np.maximum((1 + sign * mu) * p * (1 - p), 1e-6)

    return of


def approvals(
    approved: np.ndarray, bad: np.ndarray, groups: pd.DataFrame, pd_: np.ndarray | None = None
) -> pd.DataFrame:
    """For every group: how many are approved, how many of the good ones, and whether the promised risk came true."""
    rows = []
    for question in groups:
        for name in sorted(groups[question].dropna().unique()):
            m = (groups[question] == name).to_numpy()
            rows.append(
                {
                    "question": question,
                    "group": name,
                    "people": int(m.sum()),
                    "bad": bad[m].mean(),
                    "approved": approved[m].mean(),
                    "good ones approved": approved[m & (bad == 0)].mean(),
                    "expected": pd_[m].mean() if pd_ is not None else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    best = out.groupby("question")["approved"].transform("max")
    out["to the best group"] = out["approved"] / best
    return out


def ratio(approved: np.ndarray, less: np.ndarray, more: np.ndarray) -> float:
    """The approval rate of one group over that of the other. The rule of thumb of American regulators asks for 0.8 or more."""
    return float(approved[less].mean() / approved[more].mean())


def ratio_low(approved: np.ndarray, less: np.ndarray, more: np.ndarray) -> float:
    """The same ratio, at the low end of its 95% range. A rule that is only just kept on 30,000 people may be broken on the next ones."""
    a, b, n, m = approved[less].mean(), approved[more].mean(), less.sum(), more.sum()
    return float(a / b * np.exp(-1.96 * np.sqrt((1 - a) / (a * n) + (1 - b) / (b * m))))
