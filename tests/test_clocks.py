"""The two clocks, the martingale, and the value of a loan."""

import numpy as np
import pandas as pd
import pytest

from credit_intelligence import hazard, pipeline, value


def loans(n=1, credit=100_000.0, months=24, rate=0.02):
    a = credit * rate / (1 - (1 + rate) ** -months)
    return pd.DataFrame(
        {"credit": [credit] * n, "instalment": [a] * n, "planned": [float(months)] * n, "rate": [rate] * n}
    )


def test_the_hidden_interest_is_found():
    r, n = np.array([0.01, 0.03, 0.05]), np.array([12, 24, 48])
    np.testing.assert_allclose(hazard.monthly_rate((1 - (1 + r) ** -n) / r, n), r, atol=1e-8)


def test_intensity_gives_the_pd_back():
    p = np.array([0.01, 0.08, 0.5])
    np.testing.assert_allclose(1 - np.exp(-12 * hazard.intensity(p, 12)), p)


def test_the_weather_does_not_break_the_promise():
    p, w = np.array([0.0, 1e-43, 1e-12, 0.01, 0.13, 0.5, 0.95]), hazard.Weather(sigma=0.9)
    np.testing.assert_allclose(
        1 - value.survival(p, 12, w)[:, 12], p, atol=1e-6
    )  # 13% stays 13%, whatever the years are like
    assert (hazard.intensity(p[3:], weather=w) > hazard.intensity(p[3:])).all()


def test_a_true_hazard_is_a_fair_game_and_a_wrong_one_is_not():
    rng, n = np.random.default_rng(0), 20_000
    lived = rng.geometric(0.05, n)
    f = pd.DataFrame(
        {"planned": 24.0, "months": np.minimum(lived, 24).astype(float), "early": (lived < 24).astype(float)}
    )
    for h, fair_game in ((0.05, True), (0.06, False)):
        m = hazard.martingale(f, np.full((n, 24), h) * (np.arange(1, 25) < 24))
        assert (np.abs(m["M"].iloc[-1]) < m["band"].iloc[-1]) == fair_game


def test_nelson_aalen_adds_up():
    na = hazard.nelson_aalen(np.array([1, 2, 3, 3]), np.array([1, 1, 0, 0]), np.array([4, 4, 4, 4]))
    np.testing.assert_allclose(na["hazard"], [1 / 4, 1 / 3, 0])


def test_the_planted_clock_is_found(world):
    e, p = pipeline.load("early"), pipeline.Parts()
    h = e.hazard(pipeline.clock_loans(p, p.exam))
    assert h[:, :5].mean() == pytest.approx(0.04, abs=0.012)


def test_weather_formula_and_paths_agree():
    w = hazard.Weather(sigma=0.8)
    rain = w.rain(2, 20_000)
    assert rain.mean() == pytest.approx(2, abs=0.03)
    for rate in (0.05, 0.5):
        assert float(w.survival(rate, 2.0)) == pytest.approx(np.exp(-rate * rain).mean(), abs=0.004)


def test_a_safe_loan_at_the_price_of_money_is_worth_nothing():
    v, r = value.Valuation(None, None, loss=0.6, funding=0.10), 1.10 ** (1 / 12) - 1
    f = loans(rate=r)
    none = np.zeros((1, 24))
    assert v.value(np.array([0.0]), f, none)[0] == pytest.approx(0, abs=0.01)
    assert v.value(np.array([0.0]), f, none + 0.1 * (np.arange(1, 25) < 24))[0] == pytest.approx(
        0, abs=0.01
    )  # paid back early or not
    assert v.value(np.array([0.1]), f, none)[0] < 0


def test_value_agrees_with_a_simulation():
    rng, times = np.random.default_rng(1), 60_000
    f, p, e, n = loans(rate=0.03), 0.2, 0.04, 24
    v = value.Valuation(None, None, loss=0.6, funding=0.10)
    b, a = value.balance(f["credit"], f["instalment"], f["rate"], n)[0], f["instalment"][0]
    dead = rng.geometric(1 - np.exp(-hazard.intensity(np.array([p]))[0]), times)
    gone = np.where((g := rng.geometric(e, times)) < n, g, n)
    df = 1.10 ** (-np.arange(1, n + 1) / 12)
    paid = np.concatenate([[0], np.cumsum(a * df)])
    first = np.minimum(dead, n + 1)
    worth = np.where(
        first <= gone,
        paid[np.minimum(first, n) - 1] + 0.4 * b[np.minimum(first, n) - 1] * df[np.minimum(first, n) - 1],
        paid[gone] + b[gone] * df[gone - 1],
    )
    assert v.value(np.array([p]), f, np.full((1, n), e) * (np.arange(1, n + 1) < n))[0] == pytest.approx(
        worth.mean() - f["credit"][0], abs=4 * worth.std() / np.sqrt(times)
    )


def test_the_fair_rate_makes_the_value_zero_and_grows_with_the_risk():
    v, f, none = value.Valuation(None, hazard.Weather(sigma=0.8)), loans(3), np.zeros((3, 24))
    p = np.array([0.02, 0.1, 0.3])
    r = v.fair_rate(p, f, none)
    assert (np.diff(r) > 0).all()
    at = f.assign(rate=r, instalment=f["credit"] * r / (1 - (1 + r) ** -24))
    np.testing.assert_allclose(v.value(p, at, none), 0, atol=30)


def test_common_weather_makes_bad_years_worse():
    p, owed = np.full(2000, 0.08), np.full(2000, 1.0)
    alone, together = value.bad_years(p, owed, None, 2000), value.bad_years(p, owed, hazard.Weather(sigma=0.9), 2000)
    assert np.quantile(together, 0.99) > 1.5 * np.quantile(alone, 0.99)
    assert alone.mean() / 2000 == pytest.approx(0.08 * 0.6, rel=0.02)
