"""The desk, the letter, the evals, the A/B plan and the web service."""

import io
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_intelligence import ab_test, evals, explain, features, monitor, pipeline, settings
from credit_intelligence.desk import LOOK, NO, YES


def test_verdicts_follow_the_votes(world):
    d = pipeline.load("decisions")
    assert set(d["verdict"]) <= {YES, LOOK, NO}
    assert (d.loc[d["verdict"] == YES, "votes"] == 3).all() and (d.loc[d["verdict"] == NO, "votes"] == 0).all()


def test_the_desk_opens_on_every_computer(world):
    """The kept desk may only need the packages of requirements.txt, or it opens here and nowhere else."""
    needed = set()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            needed.add(module.split(".")[0])
            return super().find_class(module, name)

    Reader(io.BytesIO((settings.ARTIFACTS / "desk.pkl").read_bytes())).load()
    listed = re.findall(r"^([a-z-]+)==", (Path(__file__).parents[1] / "requirements.txt").read_text("utf-8"), re.M)
    names = {"scikit-learn": "sklearn"}
    assert needed <= {names.get(n, n) for n in listed} | {"credit_intelligence"} | set(sys.stdlib_module_names)


def test_the_limit_is_where_the_fair_rate_meets_the_cap(world):
    desk, d = pipeline.load("desk"), pipeline.load("decisions")
    clear = (d["pd"] - d["limit"]).abs() > 0.004
    assert ((d["fair_rate"] <= desk.cap) == d["yes"])[clear].mean() > 0.99


def test_reasons_add_up_to_the_score(world):
    p, e = pipeline.Parts(), pipeline.load("ensemble_fair")
    x = p.x[p.exam][:60]
    v, start = explain.shap_values(e, x)
    np.testing.assert_allclose(v.sum(axis=1) + start, e.score(x), atol=1e-4)


def test_every_refusal_has_reasons_and_none_is_protected(world):
    desk, p, d = pipeline.load("desk"), pipeline.Parts(), pipeline.load("decisions")
    no = p.of(p.exam)[(d["verdict"] == NO).to_numpy()].head(40)
    letters = desk.write(no)
    assert all(1 <= len(r) <= 4 for r in letters)
    said = " ".join(w for r in letters for w, _ in r).lower()
    assert not any(w in said for w in ("gender", "sex", "your age", "married", "children"))


def test_partial_dependence_is_the_mean_of_the_single_lines(world):
    p, e = pipeline.Parts(), pipeline.load("ensemble_fair")
    x = p.x[p.exam][:50]
    t, curves = explain.partial_dependence(e, x, ["score_mean"], 8)
    np.testing.assert_allclose(t["pd"], curves["score_mean"].mean(axis=0))


def test_evals_stop_a_desk_that_treats_groups_differently(world):
    good = evals._judge([("a", 0.9, ">=", 0.8, "law"), ("b", 0.1, "<=", 0.2, "release")])
    bad = evals._judge([("a", 0.7, ">=", 0.8, "law"), ("b", 0.1, "<=", 0.2, "release")])
    assert evals.may_be_released(good) and not evals.may_be_released(bad)
    before, after = evals.before(settings.REPORTS), evals.after(settings.REPORTS)
    assert len(before) == 13 and len(after) == 2
    assert before["eval"].str.contains("cut found on the tuning part").sum() == 1


def test_ab_test_has_the_promised_power():
    n, rng = ab_test.people_per_group(0.14, 0.11), np.random.default_rng(0)
    found = [ab_test.compare(rng.random(n) < 0.14, rng.random(n) < 0.11)["p"] < 0.05 for _ in range(400)]
    assert np.mean(found) == pytest.approx(0.8, abs=0.06)
    assert ab_test.rehearsal(np.array([0] * 9 + [1]), 2000) == pytest.approx(0.05, abs=0.015)


def test_the_alarm_rings_only_when_something_has_changed():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=20_000), rng.normal(size=20_000)
    assert monitor.psi(a, b) < 0.01 < 0.25 < monitor.psi(a, b + 1)
    p = np.full(20_000, 0.08)
    assert monitor.verdict(monitor.surprise(p, rng.random(20_000) < 0.08)) == "trust"
    assert monitor.verdict(monitor.surprise(p, rng.random(20_000) < 0.10)) == "learn again"


@pytest.fixture(scope="module")
def web(world):
    from credit_intelligence.api import app

    with TestClient(app) as client:
        yield client


ASK = {"credit": 300_000, "instalment": 15_000, "income": 150_000, "score_2": 0.5, "score_3": 0.5, "years_in_job": 3}


def test_the_web_service_answers(web):
    assert web.get("/health").json()["status"] == "ok"
    a = web.post("/decide", json=ASK).json()
    assert (
        a["verdict"] in {YES, LOOK, NO}
        and 0 < a["chance of payment difficulties"] < 1
        and len(a["record"]["model"]) == 16
    )
    worse = web.post("/decide", json=ASK | {"score_2": 0.03, "score_3": 0.03, "other": {"earlier_refused": 6}}).json()
    assert (
        worse["chance of payment difficulties"] > a["chance of payment difficulties"] and worse["what counted against"]
    )


def test_the_web_service_does_not_want_to_know(web):
    r = web.post("/decide", json=ASK | {"other": {"gender": 1}})
    assert r.status_code == 422 and "want to know" in r.json()["detail"]
    assert web.post("/decide", json=ASK | {"age": 30}).status_code == 422
    assert web.post("/decide", json=ASK | {"other": {"shoe_size": 41}}).status_code == 422
    assert "gender" in web.get("/policy").json()["never asked"]
    assert set(web.get("/policy").json()["answers used"]) == set(features.ALLOWED)


def test_every_number_of_the_reports_is_a_number(world):
    for path in settings.REPORTS.glob("*.csv"):
        assert not np.isinf(pd.read_csv(path).select_dtypes("number").to_numpy()).any(), path.name
    json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8"))
