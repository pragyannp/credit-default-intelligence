"""Where a yes becomes a no: does the cut follow from the money, and is it chosen without the exam?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_intelligence import forests, hazard, pipeline, settings, threshold, value


def some_loans(months=(6, 18, 36)):
    n, c, r = np.array(months, float), np.full(len(months), 100_000.0), np.full(len(months), 0.015)
    return pd.DataFrame({"credit": c, "instalment": c * r / (1 - (1 + r) ** -n), "planned": n, "rate": r})


def test_the_two_ends_of_a_loan_add_up_to_its_value():
    v, f, p = value.Valuation(None, hazard.Weather(sigma=0.8)), some_loans(), np.array([0.05, 0.12, 0.3])
    e = np.full((3, 36), 0.03) * (np.arange(1, 37)[None, :] < f["planned"].to_numpy()[:, None])
    soon, later = threshold.two_ends(v, p, f, e)
    np.testing.assert_allclose(p * soon + (1 - p) * later, v.value(p, f, e), rtol=1e-6, atol=1e-3)
    assert (soon < 0).all() and (later > soon).all()


def test_at_p_star_a_yes_is_worth_nothing():
    soon, later = np.array([-60.0, -40.0]), np.array([8.0, 12.0])
    p = threshold.star(soon, later)
    good, bad = threshold.two_sides(soon, later, np.array([100.0, 100.0]))
    assert p == pytest.approx(good / (good + bad)) and p * soon.sum() + (1 - p) * later.sum() == pytest.approx(0)


def test_the_best_cut_is_where_the_money_says_when_the_chances_are_true():
    rng = np.random.default_rng(5)
    p = rng.beta(1.2, 9, 200_000)
    bad, one = (rng.random(len(p)) < p).astype(int), np.ones(len(p))
    soon, later = -87 * one, 13 * one  # so the cut has to be 13%
    c = threshold.curve(p, bad, soon, later, 100 * one, rng.random(len(p)) < 0.2)
    assert threshold.candidates(p, bad, soon, later, c)["Highest value"] == pytest.approx(0.13, abs=0.021)
    wrong = threshold.curve(
        np.sqrt(p), bad, soon, later, 100 * one, rng.random(len(p)) < 0.2
    )  # the same order, but no true chances
    assert wrong.set_index("cut")["came"][0.13] < 0.5 * c.set_index("cut")["came"][0.13]


def test_the_cut_is_chosen_on_the_tuning_part(world):
    c, t = (
        pd.read_csv(settings.REPORTS / "threshold_curve.csv"),
        pd.read_csv(settings.REPORTS / "thresholds.csv").set_index("rule"),
    )
    tune = c[c["part"] == "tune"]
    assert t.loc["Highest value", "cut"] == tune.loc[tune["came"].idxmax(), "cut"]


def test_a_softened_scorecard_with_hard_labels_is_the_scorecard():
    rng = np.random.default_rng(6)
    x = pd.DataFrame(rng.normal(size=(5000, 3)), columns=["a", "b", "c"])
    bad = (rng.random(5000) < 1 / (1 + np.exp(2 - x["a"]))).astype(int).to_numpy()
    card = forests.Scorecard().fit(x, bad)
    np.testing.assert_allclose(card.soften(x, bad.astype(float)).pd(x), card.pd(x), atol=1e-3)
    assert card.soften(x, 0.5 * bad).pd(x).mean() == pytest.approx(bad.mean() / 2, abs=0.005)


def test_the_clock_hears_every_customer_once(world):
    p = pipeline.Parts()
    lives = pipeline.clock_loans(p, p.learn)
    assert lives["id"].is_unique and set(lives["id"]) <= set(p.all["id"].to_numpy()[p.learn])
