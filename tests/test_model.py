"""The three forests, the level of the risk, the search, and fairness."""

import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from credit_intelligence import calibration, explain, fair, features, forests, pipeline, settings, tuning


def test_nothing_protected_goes_in():
    assert not [n for n in features.ALLOWED if n.startswith(("p_", "q_"))]
    assert sorted(n for names in features.TOPICS.values() for n in names) == sorted(
        features.ALLOWED
    )  # every answer belongs to one topic of the letter


def test_split_is_stratified_and_nobody_is_in_two_parts(world):
    p = pipeline.Parts()
    parts = [p.learn, p.watch, p.tune, p.exam]
    assert len(np.unique(np.concatenate(parts))) == sum(map(len, parts)) == len(p.all)
    assert np.ptp([p.bad[i].mean() for i in parts]) < 0.003


def test_the_model_finds_the_planted_risk(world):
    p, d = pipeline.Parts(), pipeline.load("decisions")
    true = world.set_index("SK_ID_CURR")["risk"].loc[p.all["id"].to_numpy()[p.exam]].to_numpy()
    assert np.corrcoef(pd.Series(d["pd"]).rank(), pd.Series(true).rank())[0, 1] > 0.6


def test_directions_are_obeyed(world):
    p, e = pipeline.Parts(), pipeline.load("ensemble_plain")
    x = p.x[p.exam][:200]
    better = x.copy()
    j = features.ALLOWED.index("score_2")
    better[:, j] = np.minimum(x[:, j] + 0.2, 1)
    for name in ("XGBoost", "CatBoost"):
        assert (e.members[name].score(better) <= e.members[name].score(x) + 1e-6).all()


def test_the_line_may_bend_but_never_turns():
    rng = np.random.default_rng(0)
    v = rng.normal(size=20_000)
    true = 1 / (1 + np.exp(-(-2.5 + np.where(v > 1, 1 + 0.4 * (v - 1), v))))
    line = forests.Line().fit(v, (rng.random(len(v)) < true).astype(int))
    assert np.abs(line(v) - true).max() < 0.06
    assert (np.diff(line(np.linspace(-4, 4, 200))) > 0).all()


def test_calibration_error_of_a_true_probability_is_small():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 9, 50_000)
    bad = (rng.random(len(p)) < p).astype(int)
    assert calibration.error(p, bad) < 0.006 < calibration.error(np.clip(2 * p, 0, 1), bad)


def test_calibration_is_chosen_without_the_exam(world):
    t = pd.read_csv(settings.REPORTS / "calibration.csv")
    assert {"Nothing", "Platt", "Isotonic", "Bent line"} == set(t["way"])
    assert t.loc[t["way"] != "Nothing", "cross-validated log loss"].notna().all()


def test_a_line_that_would_tip_over_becomes_straight():
    v = np.linspace(-3, 3, 600)
    bad = np.random.default_rng(3).random(600) < forests.sigmoid(1.5 * v - 1)
    bad[v < -2] = np.arange((v < -2).sum()) < 20  # by bad luck the very safest are the ones who default
    line = forests.Line().fit(v, bad)
    assert len(set(line.slopes)) == 1 and line.slopes[0] > 0
    with pytest.raises(ValueError):
        forests.Line().fit(-v, bad)


def test_every_forest_is_heard_and_the_best_mixture_wins(world):
    t = pd.read_csv(settings.REPORTS / "voices.csv")
    for name in ("plain", "fair"):
        e, tries = pipeline.load(f"ensemble_{name}"), t[t["ensemble"] == name]
        best = tries[tries["every forest heard"]].nsmallest(1, "log loss").iloc[0]
        np.testing.assert_allclose([best[n] for n in e.members], e.voice)
        assert e.voice.min() >= forests.LEAST and e.voice.sum() == pytest.approx(1) and len(tries) == 66
        assert e.pd(pipeline.Parts().x[:50]) == pytest.approx(e.line(e.score(pipeline.Parts().x[:50])))


def test_the_search_only_sees_the_learning_part(world):
    trials = pd.read_csv(settings.REPORTS / "tuning.csv")
    assert trials["rows"].max() <= len(pipeline.Parts().learn)
    assert trials.groupby("forest")["by hand"].any().all()  # the settings by hand were among the candidates
    chosen = json.loads((settings.REPORTS / "options.json").read_text(encoding="utf-8"))
    assert chosen == tuning.best(trials)
    assert forests.XGBoost().options == chosen["XGBoost"]  # and the winner is what the forests use


def test_soft_labels_are_the_same_as_the_fair_objective():
    """With mu on both sides, the trees of the custom objective and those on soft labels are the same ones."""
    rng = np.random.default_rng(2)
    x, y, s = (
        rng.normal(size=(3000, 4)).astype(np.float32),
        rng.integers(0, 2, 3000).astype(float),
        rng.integers(0, 2, 3000).astype(float),
    )
    mu, o = 0.2, {"eta": 0.3, "max_depth": 3, "seed": 0, "nthread": 1}
    # both start at one half. A custom objective reads base_score as a raw score (0), the built-in one as a probability (0.5)
    a = xgb.train(
        {**o, "base_score": 0.0, "reg_lambda": 1.2, "min_child_weight": 1.2},
        xgb.DMatrix(x, y),
        10,
        obj=fair.objective(s, mu),
    )
    b = xgb.train(
        {**o, "base_score": 0.5, "reg_lambda": 1.0, "min_child_weight": 1.0, "objective": "binary:logistic"},
        xgb.DMatrix(x, fair.soft_labels(y, s, mu)),
        10,
    )
    np.testing.assert_allclose(
        a.predict(xgb.DMatrix(x), output_margin=True), b.predict(xgb.DMatrix(x), output_margin=True), atol=1e-5
    )


def test_the_gradient_is_the_slope_of_the_loss():
    f, y, s, mu, h = 0.3, 1.0, 0.0, 0.1, 1e-5
    p = lambda v: 1 / (1 + np.exp(-v))
    ce = lambda t, v: -(t * np.log(p(v)) + (1 - t) * np.log(1 - p(v)))
    loss = lambda v: ce(y, v) + mu * ce(s, v)
    g, _ = fair.objective(np.array([s]), mu)(np.array([f]), type("D", (), {"get_label": lambda self: np.array([y])})())
    assert g[0] == pytest.approx((loss(f + h) - loss(f - h)) / (2 * h), abs=1e-6)


def test_fairness_term_closes_the_gap():
    """30,000 invented people. A harmless answer knows the group, and the group really has more difficulties."""
    rng, n = np.random.default_rng(4), 30_000
    young = rng.random(n) < 0.3
    x = np.column_stack([rng.normal(size=n) - 1.2 * young, rng.normal(size=n)]).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(2.2 + 0.8 * x[:, 0] + 0.6 * x[:, 1]))).astype(float)
    got = []
    for mu in (0.0, 0.1, 0.3):
        m = xgb.train(
            {"eta": 0.2, "max_depth": 3, "objective": "binary:logistic", "nthread": 2},
            xgb.DMatrix(x[:15_000], fair.soft_labels(y, ~young, mu)[:15_000]),
            60,
        )
        risk = m.predict(xgb.DMatrix(x[15_000:]))
        got.append(fair.ratio(risk <= np.quantile(risk, 0.8), young[15_000:], ~young[15_000:]))
    assert got[0] + 0.02 < got[1] < got[2] - 0.02


def test_smote_before_the_split_flatters(world):
    trap = json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8"))["the smote trap"]
    assert trap["reported f2"] > trap["real f2"] + 0.1


def test_moving_an_answer_moves_what_hangs_on_it(world):
    p, at = pipeline.Parts(), {n: i for i, n in enumerate(features.ALLOWED)}
    x = p.x[p.exam][:300]
    longer = features.move(x, length=30.0, scores=0.5)
    income = x[:, at["income"]]
    np.testing.assert_allclose(longer[:, at["instalment"]], x[:, at["credit"]] / 30, rtol=1e-5)
    np.testing.assert_allclose(longer[:, at["instalment_to_income"]], longer[:, at["instalment"]] / income, rtol=1e-4)
    np.testing.assert_allclose(
        longer[:, at["burden"]] - x[:, at["burden"]],
        (longer[:, at["instalment"]] - x[:, at["instalment"]]) / income,
        atol=1e-4,
    )
    known = ~np.isnan(x[:, at["score_1"]])
    assert (longer[known, at["score_1"]] == 0.5).all() and np.isnan(longer[~known, at["score_1"]]).all()
    assert (longer[:, at["score_low"]] == longer[:, at["score_high"]]).all()


def test_the_risk_map_falls_with_the_scores(world):
    t = pd.read_csv(settings.REPORTS / "risk_maps.csv").query("map == 'scores and length'")
    risk = t.pivot(index="second", columns="first", values="pd")
    assert (risk.iloc[-1] < risk.iloc[0]).all()  # better scores, less risk, at every length
    yes = t.pivot(index="second", columns="first", values="yes")
    assert yes.iloc[-1].mean() > yes.iloc[0].mean()
    assert t["people"].between(0, 1).all()


def test_a_sum_of_two_curves_has_no_interaction():
    a, b = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7))
    flat = pd.DataFrame({"first": a.ravel(), "second": b.ravel(), "people": 1.0, "pd": (a**2 + 3 * b).ravel()})
    assert explain.interaction(flat) < 1e-6 < 0.2 < explain.interaction(flat.assign(pd=((a - 0.5) * (b - 0.5)).ravel()))
