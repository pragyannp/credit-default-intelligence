"""When: the time at which a loan ends, told by hazard processes (the reduced-form approach to credit risk).

A loan carries two clocks. One rings when the customer can't pay any more (default), the other when they pay everything back before its
time (early end). The first clock that rings ends the loan. Nobody sees the hour in advance, only the rate at which each clock tends to ring.

    tau          the random time, H_t = 1{tau <= t} the process that jumps when it rings
    lambda_t     the intensity: the chance of ringing in the next moment, given that it hasn't rung yet
    Lambda_t     the hazard process, the integral of lambda. P(tau > t) = E[exp(-Lambda_t)]
    M_t          H_t - Lambda_(t and tau), the compensated process. If the intensity is right, M is a martingale: a fair game that wins and
                 loses, and stays at zero on average. This is the test that a hazard model has to pass

The early end is learnt from 894,872 earlier loans with dates. For the default no dates exist, only whether difficulties came within the
first instalments. The three forests give that chance, and lambda = -ln(1 - PD) / window turns it into an
intensity (a little more under a common weather, see intensity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from . import settings

# ---- the early end, learnt from earlier loans ------------------------------------------------------------------------

CLOCK = [
    "month",
    "planned",
    "part",
    "ago",
    "cash",
    "credit",
    "instalment",
    "credit_to_instalment",
    "rate",
    "price_level",
    "down_payment",
    "insured",
    "new_client",
    "at_the_office",
]
ORDINARY = [c for c in CLOCK if c not in ("month", "part", "ago")]
LATELY = 12  # months. A loan that begins today is expected to be paid back as early as loans were a year ago


def monthly_rate(credit_to_instalment: np.ndarray, months: np.ndarray) -> np.ndarray:
    """The interest per month hidden in a loan: the rate at which the instalments are worth exactly the credit."""
    a, n = np.asarray(credit_to_instalment, float), np.asarray(months, float)
    low, high = np.zeros_like(a), np.full_like(a, 0.5)
    for _ in range(50):
        r = (low + high) / 2
        dearer = (1 - (1 + r) ** -n) / np.maximum(r, 1e-12) > a
        low, high = np.where(dearer, r, low), np.where(dearer, high, r)
    return np.where(a >= n, 0.0, (low + high) / 2)


def with_rate(loans: pd.DataFrame) -> pd.DataFrame:
    return loans.assign(rate=monthly_rate(loans["credit_to_instalment"], loans["planned"]).astype(np.float32))


def loan_months(loans: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """One row for every month that a loan was at risk of ending early, and whether it did. The last planned month isn't at risk any more."""
    m = np.minimum(loans["months"], loans["planned"] - 1).to_numpy(int)
    at = np.repeat(np.arange(len(loans)), m)
    month = np.concatenate([np.arange(1, k + 1) for k in m]) if len(m) else np.array([], int)
    rows = loans[ORDINARY].iloc[at].reset_index(drop=True)
    rows["month"] = month.astype(np.float32)
    rows["part"] = rows["month"] / rows["planned"]
    # the calendar: how many months before today. The first model had no calendar, and the martingale test threw it out (notebook 4)
    rows["ago"] = (
        (12 * loans["years_ago"].to_numpy(np.float32)[at] - rows["month"]).clip(0)
        if "years_ago" in loans
        else np.float32(LATELY)
    )
    ends = (loans["early"].to_numpy(bool)[at]) & (month == loans["months"].to_numpy(int)[at])
    return rows[CLOCK], ends.astype(np.float32)


@dataclass
class EarlyEnd:
    """The intensity of an early end in every month, by boosting on loan-months: log-odds that move with the age of the loan."""

    rounds: int = 300
    model: xgb.Booster | None = None

    def fit(self, loans: pd.DataFrame) -> EarlyEnd:
        return self.fit_months(*loan_months(loans))

    def fit_months(self, x: pd.DataFrame, ends: np.ndarray) -> EarlyEnd:
        self.model = xgb.train(
            {
                "objective": "binary:logistic",
                "eta": 0.1,
                "max_depth": 6,
                "min_child_weight": 50,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "nthread": settings.WORKERS,
                "seed": settings.SEED,
            },
            xgb.DMatrix(x.to_numpy(np.float32), ends),
            self.rounds,
        )
        return self

    def months_hazard(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict(xgb.DMatrix(x.to_numpy(np.float32))).astype(float)

    def hazard(self, loans: pd.DataFrame) -> np.ndarray:
        """loans x months: the chance to end in this month if the loan has lasted until then. Zero from the last planned month on."""
        longest = int(loans["planned"].max())
        out = np.zeros((len(loans), longest), np.float32)
        everything = loans.assign(months=loans["planned"], early=0)
        x, _ = loan_months(everything)
        n = (loans["planned"].to_numpy(int) - 1).clip(0)
        at = np.repeat(np.arange(len(loans)), n)
        out[at, x["month"].to_numpy(int) - 1] = self.months_hazard(x)
        return out


def nelson_aalen(months: np.ndarray, ends: np.ndarray, planned: np.ndarray) -> pd.DataFrame:
    """The hazard without any model: of all loans that were still at risk in a month, which part ended? Added up it is Lambda."""
    at_risk = np.minimum(months, planned - 1).astype(int)
    longest = at_risk.max()
    risk = np.array([(at_risk >= t).sum() for t in range(1, longest + 1)])
    end = np.bincount(months[ends == 1].astype(int), minlength=longest + 1)[1 : longest + 1]
    h = end / np.maximum(risk, 1)
    return pd.DataFrame(
        {
            "month": np.arange(1, longest + 1),
            "at_risk": risk,
            "ended": end,
            "hazard": h,
            "Lambda": np.cumsum(h),
            "error": np.sqrt(np.cumsum(end / np.maximum(risk, 1) ** 2)),
        }
    )


def martingale(loans: pd.DataFrame, h: np.ndarray) -> pd.DataFrame:
    """M_t = H_t - Lambda_(t and tau), added up over many loans, month by month, with the band in which a fair game stays (95%).

    The variance of the game is known in advance as well: the sum of h (1 - h) over everybody who is still at risk.
    """
    m = np.minimum(loans["months"], loans["planned"] - 1).to_numpy(int)
    months = np.arange(1, h.shape[1] + 1)
    risk = m[:, None] >= months[None, :]
    ends = np.zeros_like(h)
    early = loans["early"].to_numpy(bool)
    ends[np.flatnonzero(early), loans["months"].to_numpy(int)[early] - 1] = 1
    came, due = ends.sum(axis=0), (h * risk).sum(axis=0)
    spread = np.sqrt(np.cumsum((h * (1 - h) * risk).sum(axis=0)))
    return pd.DataFrame(
        {
            "month": months,
            "ended": came.cumsum(),
            "expected": due.cumsum(),
            "M": (came - due).cumsum(),
            "band": 1.96 * spread,
        }
    )


# ---- the default, from the three forests -----------------------------------------------------------------------------


def intensity(pd_: np.ndarray, window: float = settings.WINDOW, weather: Weather | None = None) -> np.ndarray:
    """The rate per month at which the default clock rings, if it rings within the window with chance PD.

    Under a common weather the clock has to run a little faster. Good and bad years don't cancel out (Jensen: E[exp(-lambda X)] > exp(-lambda E[X])),
    so with the plain rate a calibrated 13% would quietly become 12.9%. A few steps find the rate that keeps the promise."""
    target = np.log1p(-np.clip(pd_, 0, 1 - 1e-9))
    rate = -target / window
    if weather is not None:
        some = target < -1e-8  # below that the weather makes no difference, and a computer can't see it any more
        for _ in range(12):
            left = np.log(weather.survival(12 * rate, window / 12))
            rate = np.where(some, rate * target / np.where(some, left, -1.0), rate)
    return rate


# ---- a stochastic intensity: everybody stands in the same rain -------------------------------------------------------


@dataclass
class Weather:
    """lambda_t = lambda X_t (a Cox process). X is the state of the economy, 1 on average, and follows a CIR process:

        dX = kappa (1 - X) dt + sigma sqrt(X) dW

    Given the path of X the customers default independently, but they all stand in the same rain, so that bad years come together.
    E[exp(-lambda int X)] has a closed form, and so has the survival of a loan.
    """

    kappa: float = settings.RETURN_SPEED
    sigma: float = 0.5

    def survival(self, rate: np.ndarray, years: float | np.ndarray, x0: float = 1.0) -> np.ndarray:
        """E[exp(-rate int_0^t X)] for a rate per year: A(t) exp(-B(t) x0), as for a bond in the CIR model of interest rates."""
        rate, t = np.asarray(rate, float), np.asarray(years, float)
        g = np.sqrt(self.kappa**2 + 2 * self.sigma**2 * rate)
        e = np.expm1(g * t)
        below = (g + self.kappa) * e + 2 * g
        a = (2 * g * np.exp((g + self.kappa) * t / 2) / below) ** (2 * self.kappa / self.sigma**2)
        return a * np.exp(-2 * e / below * x0) ** rate

    def paths(
        self, years: float, times: int, steps: int = 52, seed: int = settings.SEED, x0: float = 1.0
    ) -> np.ndarray:
        """times x (steps * years + 1). Every step is drawn from the exact law of the process, a noncentral chi-square."""
        rng = np.random.default_rng(seed)
        n, dt = round(steps * years), 1 / steps
        c = self.sigma**2 * (1 - np.exp(-self.kappa * dt)) / (4 * self.kappa)
        d = 4 * self.kappa / self.sigma**2
        out = np.empty((times, n + 1))
        out[:, 0] = x0
        for i in range(n):
            out[:, i + 1] = c * rng.noncentral_chisquare(d, out[:, i] * np.exp(-self.kappa * dt) / c)
        return out

    def rain(self, years: float, times: int, seed: int = settings.SEED) -> np.ndarray:
        """The integral of X over the whole time, once for every possible future."""
        p = self.paths(years, times, seed=seed)
        return (p[:, 1:] + p[:, :-1]).sum(axis=1) / 2 / 52
