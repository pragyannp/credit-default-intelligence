"""The short rules (LAD): does the search find what was hidden, and does it keep its own promises?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_intelligence import features, patterns, settings


@pytest.fixture(scope="module")
def hidden():
    """20,000 invented people. One combination of two answers is dangerous, and each of the two alone is harmless."""
    rng = np.random.default_rng(3)
    x = rng.random((20_000, len(features.ALLOWED))).astype(np.float32)
    a, b = features.ALLOWED.index("score_2"), features.ALLOWED.index("years_in_job")
    trap = (x[:, a] < 0.3) & (x[:, b] < 0.4)
    return x, (rng.random(len(x)) < np.where(trap, 0.45, 0.06)).astype(int), trap


def test_a_hidden_pair_is_found(hidden):
    x, bad, trap = hidden
    t = patterns.search(x[:14_000], bad[:14_000], x[14_000:], bad[14_000:], 0.13)
    assert {q.name for q in t.patterns[0]} == {"score_2", "years_in_job"}
    assert np.corrcoef(t.says_no(x), trap)[0, 1] > 0.8


def test_directions_are_kept(hidden):
    x, bad, _ = hidden
    for q in patterns.literals(x, bad):
        way = features.QUESTIONS[q.name][0]
        assert way == 0 or q.below == (way < 0)  # a better score is never a reason for a no


def test_every_pattern_covers_enough_and_none_is_longer_than_needed(hidden):
    x, bad, _ = hidden
    b = np.column_stack([q.holds(x) for q in patterns.literals(x, bad)])
    risk = lambda p: bad[b[:, list(p)].all(axis=1)].mean()
    found = patterns.generate(b, bad)
    assert len(found) == len(set(found)) and all(list(p) == sorted(p) for p in found)
    for p in found[:: max(1, len(found) // 60)]:
        assert bad[b[:, list(p)].all(axis=1)].sum() >= patterns.FEWEST * bad.sum()
        assert all(risk(p) > risk([j for j in p if j != out]) for out in p if len(p) > 1)


def test_an_unknown_answer_fulfils_nothing():
    x = np.full((3, len(features.ALLOWED)), np.nan, np.float32)
    assert (
        not patterns.Literal("score_2", 0.5, True).holds(x).any()
        and not patterns.Literal("score_2", 0.5, False).holds(x).any()
    )


def test_a_no_is_worth_what_the_threshold_says():
    bad = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    assert patterns.worth(np.ones(8, bool), bad, 1 / 8) == pytest.approx(
        0
    )  # just as many as the threshold allows: a no is worth nothing


def test_the_report_adds_up(world):
    t = pd.read_csv(settings.REPORTS / "patterns.csv")
    assert (
        (t["new people"] <= t["people"]).all()
        and t["refused so far"].is_monotonic_increasing
        and t["caught so far"].is_monotonic_increasing
    )
