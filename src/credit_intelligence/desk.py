"""The desk: from an application to a yes, a no, or a person who takes a look, with the price of the risk and the reasons.

    PD          three forests, one voice
    lambda      the intensity of a default (hazard.py), next to the one of an early end
    fair rate   the interest at which the lender neither wins nor loses on this loan (value.py)
    verdict     yes if the fair rate is below the cap of the lender, no if it is above. If the three forests don't agree, a person looks

Instead of a fair rate for each forest, the desk computes the limit of each loan once: the highest PD that a loan at the cap still pays for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import explain, features, settings
from .forests import Ensemble, matrix
from .hazard import EarlyEnd, Weather
from .value import Term, Valuation, as_loans

YES, LOOK, NO = "yes", "a person looks", "no"


@dataclass
class Desk:
    ensemble: Ensemble
    early: EarlyEnd
    term: Term
    usual_loan: dict[str, float]  # what the early-end clock takes as usual when a new application doesn't say it
    weather: Weather
    cap: float = settings.CAP
    letter: explain.Letter | None = None
    usual_answers: np.ndarray | None = None  # of the customers who got a yes
    loss: float = settings.LOSS
    funding: float = settings.FUNDING

    @property
    def valuation(self) -> Valuation:
        return Valuation(self.early, self.weather, self.loss, self.funding)

    def loans(self, customers: pd.DataFrame) -> pd.DataFrame:
        credit = customers["credit"].to_numpy(float)
        instalment = (
            customers["instalment"].fillna(customers["credit"] / 20).to_numpy(float)
        )  # twelve applications don't say it
        return as_loans(credit, instalment, self.term.months(credit, instalment), self.usual_loan)

    def at_cap(self, loans: pd.DataFrame) -> pd.DataFrame:
        """The same loans at the highest interest the lender wants to ask for."""
        r, n, c = self.cap / 12, loans["planned"].to_numpy(float), loans["credit"].to_numpy(float)
        return loans.assign(rate=r, instalment=c * r / (1 - (1 + r) ** -n))

    def limit(self, loans: pd.DataFrame, early: np.ndarray | None = None) -> np.ndarray:
        """The highest PD that a loan at the cap still pays for. Two people with the same PD can have different limits, since their loans differ."""
        e = self.early.hazard(loans) if early is None else early
        at_cap = self.at_cap(loans)
        low, high = np.zeros(len(loans)), np.ones(len(loans)) * 0.95
        for _ in range(14):
            p = (low + high) / 2
            good = self.valuation.value(p, at_cap, e) > 0
            low, high = np.where(good, p, low), np.where(good, high, p)
        return (low + high) / 2

    def decide(self, customers: pd.DataFrame, prices: bool = False) -> pd.DataFrame:
        x = matrix(features.allowed(customers))
        s = self.ensemble.scores(x)
        pd_, each = self.ensemble.line(self.ensemble.team(s)), self.ensemble.each(s)
        loans = self.loans(customers)
        e = self.early.hazard(loans)
        limit = self.limit(loans, e)
        votes = (each <= limit[:, None]).sum(axis=1)
        out = pd.DataFrame(
            {
                "pd": pd_,
                **{n: each[:, j] for j, n in enumerate(self.ensemble.members)},
                "limit": limit,
                "votes": votes,
                "yes": pd_ <= limit,
            },
            index=customers.index,
        )
        out["verdict"] = np.select([votes == 3, votes == 0], [YES, NO], LOOK)
        out["months"], out["rate"] = loans["planned"].to_numpy(int), 12 * loans["rate"].to_numpy(float)
        if prices:
            out["fair_rate"] = 12 * self.valuation.fair_rate(pd_, loans, e)
            f = self.valuation.flows(pd_, loans, e)
            out["value"], out["expected_loss"], out["expected_months"] = f["value"], f["lost"], f["months"]
        return out

    def write(self, customers: pd.DataFrame) -> list[list[tuple[str, float]]]:
        """The reasons for the letter, the strongest first."""
        values, _ = explain.shap_values(self.ensemble, matrix(features.allowed(customers)))
        return self.letter.reasons(values)
