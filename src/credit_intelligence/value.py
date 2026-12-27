"""What a loan is worth when either clock may ring: the valuation of a defaultable claim.

Month by month, a loan that is still alive pays its instalment. If the customer pays everything back early, the lender gets the rest of the
debt and loses the interest that would have come. If the customer defaults, a part of the rest comes back and `loss` of it doesn't.

    V = - C + sum over k of  v^k S_(k-1) [ (1 - d_k) (A + e_k B_k) + d_k (1 - loss) B_(k-1) ]

C the credit, A the instalment, B_k what is still owed after k instalments, v the discount factor of the lender's own money, S the chance that
neither clock has rung, d_k and e_k the chances that the one or the other rings in month k.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from . import settings
from .hazard import EarlyEnd, Weather, intensity, monthly_rate


@dataclass
class Term:
    """The new applications don't say how long the loan runs. Earlier loans teach it: amount and instalment give the number of months."""

    model: xgb.Booster | None = None

    def fit(self, loans: pd.DataFrame) -> Term:
        cash = loans[loans["cash"] == 1]
        self.model = xgb.train(
            {"eta": 0.1, "max_depth": 5, "tree_method": "hist", "nthread": settings.WORKERS, "seed": settings.SEED},
            xgb.DMatrix(cash[["credit_to_instalment", "credit"]].to_numpy(np.float32), cash["planned"]),
            150,
        )
        return self

    def months(self, credit: np.ndarray, instalment: np.ndarray) -> np.ndarray:
        a = np.asarray(credit, float) / np.asarray(instalment, float)
        guess = self.model.predict(xgb.DMatrix(np.column_stack([a, credit]).astype(np.float32)))
        return np.clip(np.maximum(np.rint(guess / 6) * 6, np.ceil(a * 1.05)), 4, 60).astype(
            int
        )  # half years, and never free of interest


def as_loans(credit: np.ndarray, instalment: np.ndarray, months: np.ndarray, usual: dict[str, float]) -> pd.DataFrame:
    """New cash loans in the words of the early-end clock. What isn't known yet is taken as usual."""
    a = np.asarray(credit, float) / np.asarray(instalment, float)
    rate = monthly_rate(a, months)
    frame = pd.DataFrame(
        {
            "planned": months,
            "cash": 1,
            "credit": credit,
            "instalment": instalment,
            "credit_to_instalment": a,
            "rate": rate,
            "price_level": np.digitize(rate, [0.018, 0.027, 0.042]),
        }
    )
    for name in ("down_payment", "insured", "new_client", "at_the_office"):
        frame[name] = float(usual[name])
    return frame.astype(np.float32)


def balance(credit: np.ndarray, instalment: np.ndarray, rate: np.ndarray, months: int) -> np.ndarray:
    """loans x (months + 1): what is still owed after k instalments."""
    k = np.arange(months + 1)[None, :]
    c, a, r = (np.asarray(v, float)[:, None] for v in (credit, instalment, np.maximum(rate, 1e-9)))
    return np.maximum(c * (1 + r) ** k - a * ((1 + r) ** k - 1) / r, 0.0)


def survival(pd_: np.ndarray, months: int, weather: Weather | None) -> np.ndarray:
    """loans x (months + 1): the chance that the default clock hasn't rung after k months, with or without a common weather."""
    rate, k = 12 * intensity(pd_, weather=weather)[:, None], np.arange(months + 1)[None, :] / 12
    if weather is None:
        return np.exp(-rate * k)
    out = np.ones((len(pd_), months + 1))
    out[:, 1:] = weather.survival(rate, k[:, 1:])
    return out


@dataclass
class Valuation:
    early: EarlyEnd
    weather: Weather | None = None
    loss: float = settings.LOSS
    funding: float = settings.FUNDING

    def flows(self, pd_: np.ndarray, loans: pd.DataFrame, early: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Every loan taken apart: what it is worth, what it loses, what it earns. `early` may bring other chances of an early end."""
        n = loans["planned"].to_numpy(int)
        longest = int(n.max())
        e = self.early.hazard(loans)[:, :longest] if early is None else early[:, :longest]
        b = balance(loans["credit"], loans["instalment"], loans["rate"], longest)
        k = np.arange(1, longest + 1)
        runs = k[None, :] <= n[:, None]
        q = survival(pd_, longest, self.weather)
        d = 1 - q[:, 1:] / q[:, :-1]
        alive = np.cumprod(np.column_stack([np.ones(len(n)), (1 - d) * (1 - e)]), axis=1)[:, :-1] * runs
        v = (1 + self.funding) ** (-k / 12)
        a = loans["instalment"].to_numpy(float)[:, None]
        lost = alive * d * self.loss * b[:, :-1]
        paid = alive * ((1 - d) * (a + e * b[:, 1:]) + d * (1 - self.loss) * b[:, :-1])
        interest = alive * (1 - d) * loans["rate"].to_numpy(float)[:, None] * b[:, :-1]
        return {
            "value": paid @ v - loans["credit"].to_numpy(float),
            "lost": lost.sum(axis=1),
            "interest": interest.sum(axis=1),
            "months": alive.sum(axis=1),
        }

    def value(self, pd_: np.ndarray, loans: pd.DataFrame, early: np.ndarray | None = None) -> np.ndarray:
        return self.flows(pd_, loans, early)["value"]

    def fair_rate(self, pd_: np.ndarray, loans: pd.DataFrame, early: np.ndarray | None = None) -> np.ndarray:
        """The interest per month at which the lender neither wins nor loses. Everything above it is margin."""
        e = self.early.hazard(loans) if early is None else early
        low, high = np.zeros(len(loans)), np.full(len(loans), 0.25)
        n, c = loans["planned"].to_numpy(float), loans["credit"].to_numpy(float)
        for _ in range(17):
            r = np.maximum((low + high) / 2, 1e-7)
            good = self.value(pd_, loans.assign(rate=r, instalment=c * r / (1 - (1 + r) ** -n)), e) > 0
            low, high = np.where(good, low, r), np.where(good, r, high)
        return (low + high) / 2


# ---- all loans together ----------------------------------------------------------------------------------------------


def rainy(pd_: float, level: float = 0.999) -> float:
    """How bad a very bad year is by the Basel formula for consumer loans (Vasicek, "other retail"): the share of defaults in it."""
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    rho = 0.03 * w + 0.16 * (1 - w)
    return float(norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(level)) / np.sqrt(1 - rho)))


def set_weather(pd_: float, level: float = 0.999, times: int = 40_000) -> Weather:
    """How wild the common factor has to be so that its very bad year is as bad as the one in the Basel rules."""
    target = rainy(pd_, level)
    low, high = 0.05, 1.5
    for _ in range(12):
        sigma = (low + high) / 2
        w = Weather(sigma=sigma)
        share = 1 - np.exp(-12 * intensity(np.array([pd_]), weather=w)[0] * np.quantile(w.rain(1, times), level))
        low, high = (sigma, high) if share < target else (low, sigma)
    return Weather(sigma=round((low + high) / 2, 3))


def bad_years(
    pd_: np.ndarray,
    owed: np.ndarray,
    weather: Weather | None,
    times: int = 10_000,
    loss: float = settings.LOSS,
    seed: int = settings.SEED,
) -> np.ndarray:
    """The loss of the whole portfolio in many possible years. Given the weather, every customer has a fate of their own."""
    rng = np.random.default_rng(seed)
    rain = weather.rain(1, times, seed) if weather else np.ones(times)
    rate = 12 * intensity(pd_, weather=weather)
    out = np.empty(times)
    for start in range(0, times, 100):
        q = -np.expm1(-rain[start : start + 100, None] * rate[None, :]).astype(np.float32)
        out[start : start + 100] = (rng.random(q.shape, dtype=np.float32) < q) @ (owed * loss)
    return out
