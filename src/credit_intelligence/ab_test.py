"""The A/B test: planned here, and still waiting for a lender to run it.

An exam on the past can only look at people who once got a loan. Nobody knows what those who were refused would have done, and a model that
learns from its own approvals gets blinder every year. So the test needs a small group that is approved against the advice.

For nine applicants in ten the scorecard and the desk say the same, and there is nothing to test. Only the swap set matters:

    swapped in    the scorecard says no, the desk says yes
    swapped out   the scorecard says yes, the desk says no

Half of the swap set, drawn at random, follows the scorecard and the other half the desk. If the desk is right, fewer of its approved ones default.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from . import settings


def people_per_group(p1: float, p2: float, power: float = 0.8, level: float = 0.05) -> int:
    """How many approved customers each group needs, so that a true difference between two default rates is found."""
    z = NormalDist().inv_cdf(1 - level / 2) + NormalDist().inv_cdf(power)
    return int(np.ceil(z**2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))


def compare(bad_a: np.ndarray, bad_b: np.ndarray, level: float = 0.05) -> dict[str, float]:
    """The answer of the test: how much lower the default rate of group B is than that of group A, with its range and the p value."""
    a, b = bad_a.mean(), bad_b.mean()
    error = float(np.sqrt(a * (1 - a) / len(bad_a) + b * (1 - b) / len(bad_b)))
    wide = NormalDist().inv_cdf(1 - level / 2) * error
    return {
        "fewer": float(a - b),
        "low": float(a - b - wide),
        "high": float(a - b + wide),
        "p": 2 * NormalDist().cdf(-abs(a - b) / error),
    }


def rehearsal(bad: np.ndarray, people: int, times: int = 4000, seed: int = settings.SEED) -> float:
    """An A/A test, many times over: two groups without any difference. How often does the test announce one?"""
    rng, p = np.random.default_rng(seed), float(bad.mean())
    a, b = rng.binomial(people, p, times) / people, rng.binomial(people, p, times) / people
    error = np.sqrt((a * (1 - a) + b * (1 - b)) / people)
    return float((np.abs(a - b) > 1.959964 * error).mean())


def plan(card_yes: np.ndarray, desk_yes: np.ndarray, bad: np.ndarray) -> dict:
    """What a lender has to know before the first applicant is drawn. Both rules approve the same number of people."""
    inside, outside = desk_yes & ~card_yes, card_yes & ~desk_yes
    p_in, p_out = float(bad[inside].mean()), float(bad[outside].mean())
    need = people_per_group(p_out, p_in)
    whole_a, whole_b = float(bad[card_yes].mean()), float(bad[desk_yes].mean())
    return {
        "swapped in": float(inside.mean()),
        "swapped out": float(outside.mean()),
        "default rate in": p_in,
        "default rate out": p_out,
        "approved per group": need,
        "applicants": int(np.ceil(2 * need / min(inside.mean(), outside.mean()))),
        "default rate scorecard": whole_a,
        "default rate desk": whole_b,
        "approved per group without the trick": people_per_group(whole_a, whole_b),
        "applicants without the trick": int(np.ceil(2 * people_per_group(whole_a, whole_b) / card_yes.mean())),
        "false alarms": rehearsal(bad[inside | outside], need),
    }
