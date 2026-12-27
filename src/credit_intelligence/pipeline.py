"""From the two original files to a decision, one step at a time. Every step leaves its result in artifacts/ and reports/.

read      fourteen checks of the files, and the groups of people in them
tune      the hyperparameters of the three forests: random search, successive halving, stratified folds
learn     the scorecard, the three forests (plain and fair), and what every kind of question is worth
wind      the clock of the early ends, the length of new loans, and the common weather of the defaults
help      stratifying, weights, SMOTE: does the model need help with rare defaults?
calibrate how much each forest counts, and from a score to a probability: Platt, isotonic, or a line that may bend
decide    the exam: the desk against simpler rules, with ranges, for every group of people, and with other assumptions
threshold where a yes becomes a no: every cut on the tuning part, the best ones on the exam, and the border of the desk
patterns  short rules that a person can say out loud (LAD), against the desk
explain   partial dependence, ICE, ALE, permutation, SHAP, and the letters to the refused
clocks    is the early end a fair game? The interest that really came, the weather, and bad years of the whole portfolio
watch     how fast the model ages, and what the alarm would say
plan      the A/B test that is still to be run
evals     may the desk be released?
"""

from __future__ import annotations

import json
import logging
import pickle
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from . import (
    ab_test,
    calibration,
    data,
    evals,
    explain,
    fair,
    features,
    forests,
    hazard,
    imbalance,
    monitor,
    patterns,
    settings,
    threshold,
    tuning,
    value,
)
from .desk import LOOK, NO, YES, Desk
from .forests import matrix

log = logging.getLogger(__name__)
TIMES = 500  # bootstrap repetitions
CLOCK_LOANS = 150_000  # earlier loans from which the early-end clock learns
PEOPLE = 1500  # people for the slow explanations


def note(name: str, thing: object) -> None:
    """Writes a result into reports/metrics.json, from which every text and picture takes its numbers."""
    path = settings.REPORTS / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    kept[name] = thing
    text = json.dumps(kept, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def table(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    settings.REPORTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(settings.REPORTS / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    return frame


def keep(thing: object, name: str) -> None:
    settings.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (settings.ARTIFACTS / f"{name}.pkl").write_bytes(pickle.dumps(thing))


def load(name: str = "desk"):
    """Something that an earlier step has kept. These files are written by this program only and never come from elsewhere."""
    return pickle.loads((settings.ARTIFACTS / f"{name}.pkl").read_bytes())


class Parts:
    """The customers and the four parts they fall into: learn, watch (when to stop), tune (the level, the cut) and exam."""

    def __init__(self) -> None:
        self.all = data.customers()
        self.bad = self.all["bad"].to_numpy(int)
        self.learn, tune, self.exam = data.split(self.bad)
        self.watch, self.tune = (
            np.sort(half)
            for half in train_test_split(tune, train_size=0.5, stratify=self.bad[tune], random_state=settings.SEED)
        )
        self.x = matrix(features.allowed(self.all))
        self.older = (self.all["p_age"] >= 30).to_numpy(float)

    def of(self, rows: np.ndarray) -> pd.DataFrame:
        return self.all.iloc[rows].reset_index(drop=True)


def read() -> None:
    table(data.ask("01_checks"), "checks")
    c = data.customers()
    g = features.protected(c)
    rows = [
        {"question": q, "group": n, "people": len(d), "bad": d.mean()} for q in g for n, d in c["bad"].groupby(g[q])
    ]
    table(pd.DataFrame(rows), "groups_in_the_data")
    note("data", {"applicants": len(c), "bad": c["bad"].mean(), "questions allowed": len(features.ALLOWED)})


def tune() -> None:
    """Only the learning part is used. Whatever comes out is what every later step works with (forests.tuned)."""
    p = Parts()
    trials = pd.concat([tuning.halving(name, p.x[p.learn], p.bad[p.learn]) for name in tuning.SPACE], ignore_index=True)
    table(trials, "tuning")
    options = tuning.best(trials)
    (settings.REPORTS / "options.json").write_text(json.dumps(options, indent=1) + "\n", encoding="utf-8", newline="\n")
    last = trials[trials["round"] == trials["round"].max()]
    first = trials[trials["by hand"] & (trials["round"] == 1)].set_index("forest")
    note(
        "tuning",
        {
            f: {
                "settings tried": int((trials["forest"] == f).pipe(lambda m: trials[m]["trial"].nunique())),
                "fits": int((trials["forest"] == f).sum() * tuning.FOLDS),
                "log loss": float(t["log_loss"].min()),
                "auc": float(t.sort_values("log_loss")["auc"].iloc[0]),
                "by hand in the first round": float(first.loc[f, "log_loss"]),
                "best in the first round": float(
                    trials[(trials["forest"] == f) & (trials["round"] == 1)]["log_loss"].min()
                ),
                "by hand in the last round": float(t.loc[t["by hand"], "log_loss"].iloc[0])
                if t["by hand"].any()
                else None,
            }
            for f, t in last.groupby("forest")
        },
    )


def calibrate() -> None:
    """First how much each forest counts, then the line that turns their common voice into a chance. Both are found on the tuning part."""
    p, scores = Parts(), load("scores")
    rows, curves, tries, voices = [], [], [], {}
    for name in ("plain", "fair"):
        e = load(f"ensemble_{name}")
        tries.append(pd.DataFrame(e.listen(p.x[p.tune], p.bad[p.tune])).assign(ensemble=name))
        voices[name] = dict(zip(e.members, e.voice.tolist()))
        keep(e, f"ensemble_{name}")
        scores[name] = e.pd(p.x[p.exam])
        st, se = e.scores(p.x[p.tune]), e.scores(p.x[p.exam])
        own = np.column_stack([v if n == "Random forest" else forests.sigmoid(v) for n, v in zip(e.members, se.T)])
        raw = own @ e.voice
        t, x = e.team(st), e.team(se)
        rows.append(calibration.compare(t, p.bad[p.tune], x, p.bad[p.exam], raw).assign(ensemble=name))
        for way, make in calibration.WAYS.items():
            curves.append(calibration.curve(make(t, p.bad[p.tune])(x), p.bad[p.exam]).assign(way=way, ensemble=name))
        curves.append(calibration.curve(raw, p.bad[p.exam]).assign(way="Nothing", ensemble=name))
        keep(raw, f"raw_{name}")
    keep(scores, "scores")
    table(pd.concat(tries), "voices")
    note("voices", voices)
    table(pd.concat(rows), "calibration")
    table(pd.concat(curves), "calibration_curves")
    for part in ("gender", "age"):
        g, q = features.protected(p.of(p.exam))[part], load("scores")["fair"]
        out = [
            {"group": n, **calibration.judge(q[m], p.bad[p.exam][m])}
            for n in sorted(g.dropna().unique())
            for m in [(g == n).to_numpy()]
        ]
        table(pd.DataFrame(out), f"calibration_by_{part}")


# ---- learn ------------------------------------------------------------------------------------------------------------


def _boost(x: np.ndarray, y: np.ndarray, p: Parts, rows: np.ndarray, rounds: int = 1200) -> np.ndarray:
    """One quick XGBoost without directions, for comparisons in which only the questions change."""
    return forests.XGBoost(rounds).fit(x[p.learn], y[p.learn], (x[p.watch], y[p.watch])).score(x[rows])


def worth_of_questions(p: Parts) -> pd.DataFrame:
    """The same model with fewer and fewer questions: what does each kind of question add, and what does leaving it out do to the groups?"""
    raw = p.all.drop(columns=["id", "bad"]).copy()
    for name in raw.columns[~raw.dtypes.map(pd.api.types.is_numeric_dtype)]:
        raw[name] = raw[name].astype("category").cat.codes
    raw = raw.astype(np.float32)
    earlier = list(p.all.columns[p.all.columns.get_loc("earlier_applications") :])
    clean = features.ALLOWED
    sets = {
        "Everything in the file": list(raw),
        "Without gender, age and family": [n for n in raw if n[:2] != "p_"],
        "Also without job, schooling, address and friends (used from here on)": clean,
        "Also without the earlier loans": [n for n in clean if n not in earlier],
        "Also without the credit bureau scores": [n for n in clean if not n.startswith("score")],
    }
    rows, age, gender, y = (
        [],
        p.all["p_age"].to_numpy()[p.exam],
        p.all["p_gender"].to_numpy()[p.exam],
        p.bad.astype(float),
    )
    for name, cols in sets.items():
        s = _boost(raw[cols].to_numpy(), y, p, p.exam)
        yes = s <= np.quantile(s, settings.SHARE)
        rows.append(
            {
                "questions": name,
                "number": len(cols),
                "auc": roc_auc_score(y[p.exam], s),
                "caught": (~yes)[y[p.exam] == 1].mean(),
                "men to women": fair.ratio(yes, gender == "M", gender == "F"),
                "under 30 to others": fair.ratio(yes, age < 30, age >= 30),
            }
        )
    return pd.DataFrame(rows)


def proxies(p: Parts) -> tuple[pd.DataFrame, dict[str, float]]:
    """How well do harmless questions give away who somebody is? 0.5 is not at all, 1 is completely."""
    rows, whole = [], {}
    given = p.all["p_gender"].notna().to_numpy()
    for name, y in {
        "gender": (p.all["p_gender"] == "F").to_numpy(float),
        "under 30": (p.all["p_age"] < 30).to_numpy(float),
    }.items():
        whole[name] = roc_auc_score(y[p.exam], _boost(p.x, y, p, p.exam, 400))
        for j, q in enumerate(features.ALLOWED):
            v = p.x[p.exam, j]
            ok = ~np.isnan(v) & given[p.exam]
            a = roc_auc_score(y[p.exam][ok], v[ok])
            b = roc_auc_score(p.bad[p.exam][ok], v[ok])
            rows.append(
                {"secret": name, "question": q, "tells the secret": max(a, 1 - a), "tells the default": max(b, 1 - b)}
            )
    return pd.DataFrame(rows).sort_values(["secret", "tells the secret"], ascending=[True, False]), whole


def price_of_fairness(p: Parts) -> tuple[pd.DataFrame, pd.DataFrame]:
    """XGBoost alone with a stronger and stronger fairness term, and once with the sign as the paper prints it. The second table looks at
    every group on the exam, for a lender that approves few people and for one that approves nearly everybody."""
    rows, every, y = [], [], p.bad.astype(float)
    groups = features.protected(p.of(p.exam))[["gender", "age"]]
    age = p.all["p_age"].to_numpy()
    for mu in settings.MU:
        t = fair.soft_labels(y, p.older, mu)
        m = forests.XGBoost().fit(p.x[p.learn], t[p.learn], (p.x[p.watch], t[p.watch]))
        for part, at in (("tune", p.tune), ("exam", p.exam)):
            s = m.score(p.x[at])
            yes = s <= np.quantile(s, settings.SHARE)
            rows.append(
                {
                    "mu": mu,
                    "part": part,
                    "auc": roc_auc_score(y[at], s),
                    "caught": (~yes)[y[at] == 1].mean(),
                    "under 30 to others": fair.ratio(yes, age[at] < 30, age[at] >= 30),
                    "at least": fair.ratio_low(yes, age[at] < 30, age[at] >= 30),
                }
            )
        for share in (0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
            yes = s <= np.quantile(s, share)
            told = {
                "mu": mu,
                "share": share,
                "auc": rows[-1]["auc"],
                "caught": (~yes)[p.bad[p.exam] == 1].mean(),
                "bad among approved": p.bad[p.exam][yes].mean(),
            }
            every.append(fair.approvals(yes, p.bad[p.exam], groups).drop(columns="expected").assign(**told))
    d = xgb.DMatrix(p.x[p.learn], y[p.learn], nthread=settings.WORKERS)
    start = float(
        np.log(y.mean() / (1 - y.mean()))
    )  # with an objective of one's own, XGBoost reads this as a raw score, not as a probability
    options = {
        **forests.XGBoost().options,
        "base_score": start,
        "nthread": settings.WORKERS,
        "seed": settings.SEED,
        "tree_method": "hist",
    }
    m = xgb.train(options, d, 400, obj=fair.objective(p.older[p.learn], 0.05, sign=-1))
    s = m.predict(xgb.DMatrix(p.x[p.exam]), output_margin=True)
    yes = s <= np.quantile(s, settings.SHARE)
    rows.append(
        {
            "mu": 0.05,
            "part": "exam, sign as printed",
            "auc": roc_auc_score(y[p.exam], s),
            "caught": (~yes)[y[p.exam] == 1].mean(),
            "under 30 to others": fair.ratio(yes, age[p.exam] < 30, age[p.exam] >= 30),
        }
    )
    return pd.DataFrame(rows), pd.concat(every)


def clock_loans(p: Parts, rows: np.ndarray, most: int | None = None) -> pd.DataFrame:
    """One earlier loan for each customer of one part, drawn by lot. Nobody is both in the learning and in the test.

    One for each, and not all of them, because a new application is one loan as well. Customers with many earlier loans pay back early much more
    often. When each of their loans counted, the clock expected 5.5% too many early ends, and failed its eval."""
    loans = hazard.with_rate(data.loan_lives())
    loans = (
        loans[loans["id"].isin(p.all["id"].to_numpy()[rows])]
        .sample(frac=1, random_state=settings.SEED)
        .drop_duplicates("id")
    )
    return loans.head(most or len(loans)).sort_values("loan").reset_index(drop=True)


def learn() -> None:
    p = Parts()
    y = p.bad.astype(float)
    table(worth_of_questions(p), "questions")
    told, whole = proxies(p)
    table(told, "proxies")
    note("proxies", whole)
    log.info("the questions have been weighed")
    price, every = price_of_fairness(p)
    table(price, "price_of_fairness")
    table(every, "price_of_fairness_groups")
    ok = price[(price["part"] == "tune") & (price["at least"] >= settings.FAIR)]
    mu = float(ok["mu"].min()) if len(ok) else max(settings.MU)
    log.info("fairness term %.2f", mu)
    card = forests.Scorecard().fit(p.all.iloc[p.learn][features.ALLOWED], p.bad[p.learn])
    keep(card, "scorecard")
    table(
        pd.DataFrame({"question": list(card.value), "information value": list(card.value.values())}).sort_values(
            "information value", ascending=False
        ),
        "information_value",
    )
    kept = {
        "card": card.pd(p.all.iloc[p.exam][features.ALLOWED]),
        "card tune": card.pd(p.all.iloc[p.tune][features.ALLOWED]),
    }
    age, tries = p.all["p_age"].to_numpy()[p.tune], [m for m in settings.MU if m >= mu]
    for name, strengths in (("plain", [0.0]), ("fair", tries)):
        for mu in strengths:  # XGBoost has named a strength. The three together must keep the rule as well, and if they don't, they take the next one
            t = fair.soft_labels(y, p.older, mu)
            e = forests.Ensemble().fit(p.x[p.learn], t[p.learn], (p.x[p.watch], t[p.watch]), (p.x[p.tune], y[p.tune]))
            v = e.score(p.x[p.tune])
            low = fair.ratio_low(v <= np.quantile(v, settings.SHARE), age < 30, age >= 30)
            log.info(
                "three forests with mu = %g: under 30s approved at least %.3f as often, on the tuning part", mu, low
            )
            if low >= settings.FAIR:
                break
        keep(e, f"ensemble_{name}")
        s = e.scores(p.x[p.exam])
        kept[name], kept[f"{name} each"] = e.line(e.team(s)), e.each(s)
        log.info("three forests, %s: AUC %.4f", name, roc_auc_score(p.bad[p.exam], kept[name]))
    keep(kept, "scores")
    note("fairness term", mu)


def wind() -> None:
    """The two clocks are wound up: when loans end early, how long new ones run, and the weather over the defaults."""
    p = Parts()
    y = p.bad
    loans = clock_loans(p, p.learn, CLOCK_LOANS)
    keep(hazard.EarlyEnd().fit(loans), "early")
    keep(value.Term().fit(loans), "term")
    usual = loans[loans["cash"] == 1][["down_payment", "insured", "new_client", "at_the_office"]].mean()
    keep({str(k): float(v) for k, v in usual.items()}, "usual_loan")  # plain, so that the desk opens on every computer
    weather = value.set_weather(float(y.mean()))
    keep(weather, "weather")
    note(
        "weather",
        {
            "kappa": weather.kappa,
            "sigma": weather.sigma,
            "defaults in a very bad year (Basel)": value.rainy(float(y.mean())),
        },
    )


def help_() -> None:
    p = Parts()
    table(imbalance.compare(p.x, p.bad, p.learn, p.tune, p.exam), "imbalance")
    note(
        "the smote trap",
        imbalance.smote_before_the_split(p.x, p.bad, p.exam, np.concatenate([p.learn, p.watch, p.tune])),
    )
    parts = {n: float(p.bad[getattr(p, n)].mean()) for n in ("learn", "watch", "tune", "exam")}
    rng = np.random.default_rng(settings.SEED)
    by_luck = [p.bad[rng.choice(len(p.bad), 2000, replace=False)].mean() for _ in range(1000)]
    note(
        "stratified",
        {**parts, "2,000 people drawn at random, 95% range": np.quantile(by_luck, [0.025, 0.975]).tolist()},
    )


# ---- decide -----------------------------------------------------------------------------------------------------------


def make_desk(name: str = "fair", **options) -> Desk:
    return Desk(load(f"ensemble_{name}"), load("early"), load("term"), load("usual_loan"), load("weather"), **options)


def _line(name: str, score: np.ndarray, yes: np.ndarray, c: pd.DataFrame) -> dict:
    bad, age, gender = c["bad"].to_numpy(int), c["p_age"].to_numpy(), c["p_gender"].to_numpy()
    money = c["credit"].to_numpy(float)
    return {
        "rule": name,
        "auc": roc_auc_score(bad, score) if len(np.unique(score)) > 1 else 0.5,
        "approved": yes.mean(),
        "bad among approved": bad[yes].mean(),
        "caught": (~yes)[bad == 1].mean(),
        "good ones refused": (~yes)[bad == 0].mean(),
        "money in difficulty": (money * bad)[yes].sum() / money[yes].sum(),
        "men to women": fair.ratio(yes, gender == "M", gender == "F"),
        "under 30 to others": fair.ratio(yes, age < 30, age >= 30),
    }


def against(a: np.ndarray, b: np.ndarray, bad: np.ndarray, share: float) -> dict[str, list[float]]:
    """How much better b ranks than a, on many exams drawn with replacement from the exam (paired, so that luck hits both alike)."""
    rng, rows = np.random.default_rng(settings.SEED), []
    for _ in range(TIMES):
        i = rng.integers(0, len(bad), len(bad))
        u, v, y = a[i], b[i], bad[i]
        ya, yb = u <= np.quantile(u, share), v <= np.quantile(v, share)
        rows.append(
            [
                roc_auc_score(y, v) - roc_auc_score(y, u),
                (~yb)[y == 1].mean() - (~ya)[y == 1].mean(),
                y[yb].mean() - y[ya].mean(),
            ]
        )
    r = np.array(rows)
    return {
        n: [float(r[:, j].mean()), *np.quantile(r[:, j], [0.025, 0.975]).tolist()]
        for j, n in enumerate(("auc", "caught", "bad among approved"))
    }


def fair_card(p: Parts) -> tuple[float, np.ndarray]:
    """The old scorecard with the same fairness term. Without it the desk would be compared with a rule that nobody should use. The strength is
    chosen as for the forests: the smallest one that keeps the four fifths for certain on the tuning part. Returns it with the scores of the exam."""
    x = p.all[features.ALLOWED]
    card, age = load("scorecard"), p.all["p_age"].to_numpy()[p.tune]
    for mu in settings.MU:
        soft = card.soften(x.iloc[p.learn], fair.soft_labels(p.bad, p.older, mu)[p.learn])
        v = soft.pd(x.iloc[p.tune])
        if fair.ratio_low(v <= np.quantile(v, settings.SHARE), age < 30, age >= 30) >= settings.FAIR:
            break
    return mu, soft.pd(x.iloc[p.exam])


def decide() -> None:
    p, s = Parts(), load("scores")
    c = p.of(p.exam)
    bad = c["bad"].to_numpy(int)
    desk = make_desk()
    d = desk.decide(c, prices=True)
    yes = d["yes"].to_numpy(bool)
    share = float(yes.mean())
    x = p.x[p.exam]
    usual = np.nanmedian(x[yes], axis=0)
    desk.usual_answers = usual
    keep(desk, "desk")
    keep(d, "decisions")
    cut = lambda v: v <= np.quantile(v, share)
    rows = [
        _line("Everybody gets a yes", np.zeros(len(c)), np.ones(len(c), bool), c),
        _line("Scorecard", s["card"], cut(s["card"]), c),
    ]
    mu, equal = fair_card(p)
    rows.append(_line("Scorecard with the fairness term", equal, cut(equal), c))
    note(
        "against an equally fair scorecard",
        {"strength": mu, "three fair forests": against(equal, s["fair"], bad, share)},
    )
    rows += [
        _line(f"{n} alone", s["plain each"][:, j], cut(s["plain each"][:, j]), c) for j, n in enumerate(forests.NAMES)
    ]
    rows += [
        _line("Three forests", s["plain"], cut(s["plain"]), c),
        _line("Three fair forests", s["fair"], cut(s["fair"]), c),
        _line("The desk: three fair forests and two clocks", d["pd"].to_numpy(), yes, c),
    ]
    table(pd.DataFrame(rows), "rules")
    # the same risk: how many more can get a yes?
    risk_of_card = bad[cut(s["card"])].mean()
    more = {}
    for n in ("plain", "fair"):
        o = np.argsort(s[n], kind="stable")
        running = np.cumsum(bad[o]) / np.arange(1, len(o) + 1)
        more[n] = float((np.flatnonzero(running <= risk_of_card).max() + 1) / len(o)) - share
    note(
        "against the scorecard",
        {
            "three forests": against(s["card"], s["plain"], bad, share),
            "three fair forests": against(s["card"], s["fair"], bad, share),
            "XGBoost alone to three forests": against(s["plain each"][:, 1], s["plain"], bad, share),
            "more yes at the same risk": more,
        },
    )
    note(
        "scores",
        {
            n: {
                "auc": roc_auc_score(bad, s[n]),
                "pr_auc": average_precision_score(bad, s[n]),
                "brier": brier_score_loss(bad, s[n]),
                "calibration error": calibration.error(s[n], bad),
                "ks": float(ks_2samp(s[n][bad == 1], s[n][bad == 0]).statistic),
            }
            for n in ("card", "plain", "fair")
        },
    )
    f2 = {
        n: {
            "cut": (t := imbalance.best_f2(e.pd(p.x[p.tune]), p.bad[p.tune])),
            "f2": imbalance.report(s[n], bad, t)["f2_best"],
        }
        for n, e in (("plain", load("ensemble_plain")), ("fair", desk.ensemble))
    }
    note("f2", f2)
    v = (
        d.groupby("verdict")
        .agg(people=("pd", "size"), pd=("pd", "mean"))
        .assign(bad=pd.Series(bad).groupby(d["verdict"]).mean())
    )
    table(v.assign(share=v["people"] / len(d)).reindex([YES, LOOK, NO]).reset_index(), "verdicts")
    # every group of people
    g = features.protected(c)
    g["gender and age"] = g["gender"] + ", " + g["age"].str.lower()
    out = [
        fair.approvals(a, bad, g, q).assign(rule=n)
        for n, a, q in (
            ("Scorecard", cut(s["card"]), s["card"]),
            ("Three forests", cut(s["plain"]), s["plain"]),
            ("The desk", yes, d["pd"].to_numpy()),
        )
    ]
    table(pd.concat(out), "groups")
    # prices, and other assumptions
    note(
        "prices",
        {
            "fair rate": d["fair_rate"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
            "charged": d["rate"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
            "expected months": float(d["expected_months"].mean()),
            "planned months": float(d["months"].mean()),
            "refused although the offered rate would pay": float((~yes & (d["value"] > 0).to_numpy()).mean()),
            "pays at the offered rate": float((d["value"] > 0).mean()),
        },
    )
    note("without the second clock", _one_clock(desk, c, d))
    table(what_if(desk, c, d, bad), "what_if")


def _one_clock(desk: Desk, c: pd.DataFrame, d: pd.DataFrame) -> dict[str, float]:
    """What the same loans would seem to be worth to somebody who forgets that customers pay back early."""
    loans = desk.loans(c)
    e = desk.early.hazard(loans)
    pd_ = d["pd"].to_numpy()
    two, one = desk.valuation.flows(pd_, loans, e), desk.valuation.flows(pd_, loans, e * 0)
    total = c["credit"].sum()
    return {
        "value per 100 lent": 100 * two["value"].sum() / total,
        "without early ends": 100 * one["value"].sum() / total,
        "months": float(two["months"].mean()),
        "months without early ends": float(one["months"].mean()),
    }


def what_if(desk: Desk, c: pd.DataFrame, d: pd.DataFrame, bad: np.ndarray) -> pd.DataFrame:
    """Other assumptions: how many decisions change, and does the picture stay the same?"""
    from dataclasses import replace

    base, age = d["yes"].to_numpy(bool), c["p_age"].to_numpy()
    loans = desk.loans(c)
    e = desk.early.hazard(loans)
    rows = []

    def add(name: str, other: Desk, pd_: np.ndarray) -> None:
        yes = pd_ <= other.limit(loans, e)
        rows.append(
            {
                "assumption": name,
                "approved": yes.mean(),
                "bad among approved": bad[yes].mean(),
                "caught": (~yes)[bad == 1].mean(),
                "same answer": (yes == base).mean(),
                "under 30 to others": fair.ratio(yes, age < 30, age >= 30),
            }
        )

    q = d["pd"].to_numpy()
    add("As used", desk, q)
    for cap in (0.15, 0.24, 0.36):
        add(f"The lender's cap is {cap:.0%}", replace(desk, cap=cap), q)
    for loss in (0.4, 0.8):
        add(f"{loss:.0%} of what is owed is lost", replace(desk, loss=loss), q)
    for funding in (0.08, 0.12):
        add(f"Money and running costs take {funding:.0%}", replace(desk, funding=funding), q)
    for window in (
        6,
        18,
    ):  # the same chance over a shorter or longer window is another intensity, which is the same as another PD in twelve months
        add(f"Difficulties were seen within {window} months", desk, 1 - (1 - q) ** (settings.WINDOW / window))
    return pd.DataFrame(rows)


def threshold_() -> None:
    """The cut is chosen on the tuning part, and the exam sees each candidate once."""
    p, desk, d = Parts(), load("desk"), load("decisions")
    seen = {}
    for name, rows in (("tune", p.tune), ("exam", p.exam)):
        c = p.of(rows)
        loans = desk.at_cap(desk.loans(c))
        e = desk.early.hazard(loans)
        q = d["pd"].to_numpy() if name == "exam" else desk.ensemble.pd(p.x[rows])
        soon, later = threshold.two_ends(desk.valuation, q, loans, e)
        seen[name] = {
            "q": q,
            "bad": p.bad[rows],
            "soon": soon,
            "later": later,
            "credit": c["credit"].to_numpy(float),
            "young": (c["p_age"] < 30).to_numpy(),
            "loans": loans,
            "early": e,
        }
    t, x = seen["tune"], seen["exam"]
    of = lambda s, *names: [s[n] for n in names]
    curves = {n: threshold.curve(*of(s, "q", "bad", "soon", "later", "credit", "young")) for n, s in seen.items()}
    table(pd.concat([c.assign(part=n) for n, c in curves.items()]), "threshold_curve")
    cuts = threshold.candidates(*of(t, "q", "bad", "soon", "later"), curves["tune"])
    limit, judge = d["limit"].to_numpy(), of(x, "bad", "soon", "later", "credit", "young")
    rows = [threshold.rule(n, x["q"] <= c, c, *judge) for n, c in cuts.items()] + [
        threshold.rule("A limit for every loan", x["q"] <= limit, None, *judge)
    ]
    table(pd.DataFrame(rows), "thresholds")
    table(threshold.border(x["q"], limit, *judge[:4], TIMES), "threshold_border")
    worth = lambda s: np.where(s["bad"] == 1, s["soon"], s["later"])
    luck = threshold.how_sure(t["q"], worth(t), TIMES)
    best, exam = cuts["Highest value"], curves["exam"].set_index("cut")["came"]
    # the same border with chances that weren't calibrated, or were calibrated in another way
    ways, team = {"Nothing": load("raw_fair")}, desk.ensemble.team(desk.ensemble.scores(p.x[p.tune]))
    ways |= {
        n: make(team, t["bad"])(desk.ensemble.team(desk.ensemble.scores(p.x[p.exam])))
        for n, make in calibration.WAYS.items()
    }
    lender = [{"way": n, **threshold.rule(n, q <= limit, None, *judge)} for n, q in ways.items()]
    table(pd.DataFrame(lender).drop(columns=["rule", "cut"]), "threshold_by_calibration")
    yes = {n: x["q"] <= c for n, c in cuts.items()} | {"desk": x["q"] <= limit}
    money = (worth(x), x["credit"], TIMES)
    near = (
        np.abs(t["q"] / desk.limit(t["loans"], t["early"]) - 1) < 0.15
    )  # the decision is made at the border, and so its loans are the ones to ask
    note(
        "threshold",
        {
            "cuts": cuts,
            "average loan: brings when good, costs when bad": threshold.two_sides(t["soon"], t["later"], t["credit"]),
            "loan at the border: brings when good, costs when bad": threshold.two_sides(
                t["soon"][near], t["later"][near], t["credit"][near]
            ),
            "best cut, 95% range": np.quantile(luck, [0.025, 0.975]).tolist(),
            "best cut on the exam": float(exam.idxmax()),
            "share of the best possible value on the exam": float(exam[best] / exam.max()),
            "limits of the desk": np.quantile(limit, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
            "a limit for every loan against the best cut": threshold.gain(yes["Highest value"], yes["desk"], *money),
            "the best cut against one half": threshold.gain(yes["One half"], yes["Highest value"], *money),
            "the best cut against the best F2": threshold.gain(yes["Best F2"], yes["Highest value"], *money),
            "calibrated against not calibrated": threshold.gain(ways["Nothing"] <= limit, yes["desk"], *money),
        },
    )


def patterns_() -> None:
    """How far do a few sentences get? They are found on the learning part, chosen on the part that also stops the trees, and the exam judges them."""
    p, d = Parts(), load("decisions")
    limit = float(d["limit"].median())
    t = patterns.search(p.x[p.learn], p.bad[p.learn], p.x[p.watch], p.bad[p.watch], limit)
    keep(t, "patterns")
    x, bad, young = p.x[p.exam], p.bad[p.exam], p.all["p_age"].to_numpy()[p.exam] < 30
    fires, no, rows = t.fires(x), np.zeros(len(bad), bool), []
    for j, words in enumerate(t.words()):
        new = fires[:, j] & ~no
        no |= new
        rows.append(
            {
                "pattern": words,
                "people": int(fires[:, j].sum()),
                "bad": bad[fires[:, j]].mean(),
                "new people": int(new.sum()),
                "bad among the new": bad[new].mean(),
                "refused so far": no.mean(),
                "caught so far": no[bad == 1].mean(),
                "worth so far": patterns.worth(no, bad, limit),
            }
        )
    table(pd.DataFrame(rows), "patterns")
    q = d["pd"].to_numpy()
    look, forests_no = (d["verdict"] == LOOK).to_numpy(), q > limit
    as_many = q > np.quantile(q, 1 - no.mean())
    note(
        "patterns",
        {
            "found": t.found,
            "kept": len(t.patterns),
            "purity": t.pure,
            "refused": no.mean(),
            "caught": no[bad == 1].mean(),
            "caught by the forests with as many noes": as_many[bad == 1].mean(),
            "share of what the forests are worth": patterns.worth(no, bad, limit)
            / patterns.worth(forests_no, bad, limit),
            "under 30 to others": fair.ratio(~no, young, ~young),
            "a person looks, and a pattern fits": {"people": int((look & no).sum()), "bad": bad[look & no].mean()},
            "a person looks, and none fits": {"people": int((look & ~no).sum()), "bad": bad[look & ~no].mean()},
        },
    )


# ---- explain ----------------------------------------------------------------------------------------------------------


def explain_() -> None:
    p, desk, d = Parts(), load("desk"), load("decisions")
    x, bad, e = p.x[p.exam], p.bad[p.exam], desk.ensemble
    rng = np.random.default_rng(settings.SEED)
    some = np.sort(rng.choice(len(x), min(PEOPLE, len(x)), replace=False))
    shapes, curves = explain.partial_dependence(e, x[some])
    table(shapes, "partial_dependence")
    keep({n: c[:200] for n, c in curves.items()}, "ice")
    table(explain.partial_dependence(e, x[some], explain.ALONE)[0], "partial_dependence_alone")
    table(pd.concat([explain.ale(e, x[some], n) for n in explain.ALONE]), "ale")
    few = some[: PEOPLE // 3]
    here = p.of(p.exam[few])

    def limit(length: float) -> np.ndarray:  # how much risk these loans could carry if they ran that long
        return desk.limit(desk.loans(here.assign(instalment=here["credit"] / length)))

    maps = [explain.risk_map(e, x[few], n, limit if n == "scores and length" else None) for n in explain.MAPS]
    table(pd.concat(maps), "risk_maps")
    note("interactions (Friedman's H)", {n: explain.interaction(t) for n, t in zip(explain.MAPS, maps)})
    log.info("the shapes are drawn")
    more = np.sort(rng.choice(len(x), min(12_000, len(x)), replace=False))
    single = explain.permutation(e, x[more], bad[more])
    topics = table(explain.permutation(e, x[more], bad[more], features.TOPICS), "permutation_topics")
    log.info("the answers are shuffled: %s matters most", topics["name"][0])
    refused = np.flatnonzero(d["verdict"].to_numpy() == NO)
    refused = np.sort(rng.choice(refused, min(PEOPLE // 2, len(refused)), replace=False))
    approved = np.flatnonzero(d["verdict"].to_numpy() == YES)
    approved = np.sort(rng.choice(approved, min(PEOPLE // 2, len(approved)), replace=False))
    v_no, b_no = explain.shap_values(e, x[refused])
    v_yes, b_yes = explain.shap_values(e, x[approved])
    gap = max(
        np.abs(v.sum(axis=1) + b - e.score(x[i])).max() for v, b, i in ((v_no, b_no, refused), (v_yes, b_yes, approved))
    )
    gain = pd.Series(e.members["XGBoost"].model.get_score(importance_type="total_gain"))
    gain.index = [features.ALLOWED[int(i[1:])] for i in gain.index]
    share = d["verdict"].eq(NO).mean() / (d["verdict"].eq(NO).mean() + d["verdict"].eq(YES).mean())
    size = pd.Series(
        share * np.abs(v_no).mean(axis=0) + (1 - share) * np.abs(v_yes).mean(axis=0), index=features.ALLOWED
    )
    imp = (
        single.set_index("name")
        .assign(shap=size, gain=gain / gain.sum())
        .fillna(0)
        .rename_axis("question")
        .reset_index()
    )
    table(imp.sort_values("auc_lost", ascending=False), "importance")
    # the letters
    desk.letter = explain.Letter(v_yes.mean(axis=0))
    keep(desk, "desk")
    keep(
        {
            "refused": refused,
            "approved": approved,
            "values refused": v_no,
            "values approved": v_yes,
            "x": x[np.concatenate([refused, approved])],
        },
        "shap",
    )
    reasons = desk.letter.reasons(v_no)
    limit = d["limit"].to_numpy()[refused]
    after = explain.without_reasons(e, x[refused], reasons, desk.usual_answers)
    names = list(features.TOPICS)
    by_luck = [[(names[j], 1.0) for j in rng.choice(len(names), len(r), replace=False)] for r in reasons]
    other = explain.without_reasons(e, x[refused], by_luck, desk.usual_answers)
    count = pd.Series([len(r) for r in reasons])
    said = pd.Series([t for r in reasons for t, _ in r]).value_counts() / len(reasons)
    first = pd.Series([r[0][0] for r in reasons if r]).value_counts() / len(reasons)
    table(
        pd.DataFrame({"named": said, "named first": first})
        .fillna(0)
        .sort_values("named", ascending=False)
        .rename_axis("topic")
        .reset_index(),
        "reasons",
    )
    note(
        "letters",
        {
            "refused people looked at": len(refused),
            "with at least one reason": float((count > 0).mean()),
            "reasons on average": float(count.mean()),
            "largest gap between the sum of reasons and the score": float(gap),
            "would get a yes without the named reasons": float((after <= limit).mean()),
            "with as many topics drawn by luck": float((other <= limit).mean()),
        },
    )
    # do the directions hold for the whole ensemble, although the random forest is free?
    turns = {}
    for n in features.ALLOWED:
        way = features.QUESTIONS[n][0]
        if way and n in curves:
            step = way * np.diff(curves[n], axis=1)
            turns[n] = float((step < -0.002).mean())
    note("steps against the direction", turns)


# ---- the clocks -------------------------------------------------------------------------------------------------------


def clocks() -> None:
    p, early, weather = Parts(), load("early"), load("weather")
    one = clock_loans(p, p.exam)
    h = early.hazard(one)
    without = hazard.EarlyEnd().fit(clock_loans(p, p.learn, CLOCK_LOANS).drop(columns="years_ago"))
    blind = without.hazard(one.drop(columns="years_ago"))
    game = hazard.martingale(one, h).assign(clock="with the calendar")
    table(pd.concat([game, hazard.martingale(one, blind).assign(clock="without the calendar")]), "martingale")
    groups = {
        "All": one["cash"] >= 0,
        "Cash loans": one["cash"] == 1,
        "Loans for goods": one["cash"] == 0,
        "Dear loans": one["price_level"] == 3,
        "Cheap loans": one["price_level"] <= 1,
        "New customers": one["new_client"] == 1,
        "Begun within 18 months": one["years_ago"] < 1.5,
        "Begun over 3 years ago": one["years_ago"] >= 3,
    }
    rows = []
    for name, m in groups.items():
        for clock, hh in (("with the calendar", h), ("without the calendar", blind)):
            last = hazard.martingale(one[m], hh[m.to_numpy()]).iloc[-1]
            rows.append(
                {
                    "loans": name,
                    "clock": clock,
                    "number": int(m.sum()),
                    "ended": last["ended"],
                    "expected": last["expected"],
                    "z": last["M"] / (last["band"] / 1.96),
                }
            )
    table(pd.DataFrame(rows), "martingale_groups")
    na = [
        hazard.nelson_aalen(q["months"].to_numpy(), q["early"].to_numpy(), q["planned"].to_numpy()).assign(kind=k)
        for k, q in (("cash", one[one["cash"] == 1]), ("goods", one[one["cash"] == 0]))
    ]
    table(pd.concat(na), "nelson_aalen")
    # the interest that really came, on cash loans whose plan is over
    over = ((12 * one["years_ago"] > one["planned"] + 1) & (one["cash"] == 1)).to_numpy()
    k = one[over].reset_index(drop=True)
    hh, n, m = early.hazard(k), k["planned"].to_numpy(int)[:, None], k["months"].to_numpy(int)[:, None]
    t = np.arange(1, hh.shape[1] + 1)[None, :]
    earned = (
        k["rate"].to_numpy(float)[:, None]
        * value.balance(k["credit"], k["instalment"], k["rate"], hh.shape[1])[:, :-1]
        * (t <= n)
    )
    alive = np.cumprod(np.column_stack([np.ones(len(k)), 1 - hh]), axis=1)[:, :-1]
    plan = earned.sum()
    note(
        "interest",
        {
            "loans": len(k),
            "came": 100 * float((earned * (t <= m)).sum() / plan),
            "the clock said": 100 * float((earned * alive).sum() / plan),
        },
    )
    guess = load("term").months(k["credit"], k["instalment"])
    note(
        "term",
        {
            "exact": float((guess == k["planned"]).mean()),
            "within half a year": float((np.abs(guess - k["planned"]) <= 6).mean()),
        },
    )
    # the weather: closed form against simulation, and bad years of the approved
    rain = weather.rain(1, 40_000)
    rate = 12 * hazard.intensity(np.array([0.08]))
    note(
        "closed form",
        {
            "survival, formula": float(weather.survival(rate, 1.0)[0]),
            "survival, 40,000 paths": float(np.exp(-rate * rain).mean()),
            "error of the paths": float(np.exp(-rate * rain).std() / 200),
        },
    )
    d, c = load("decisions"), p.of(p.exam)
    yes = d["yes"].to_numpy(bool)
    owed, q = c["credit"].to_numpy(float), d["pd"].to_numpy()
    lost = {}
    for name, who in (("everybody", np.ones(len(yes), bool)), ("the approved", yes)):
        for sky, w in (("common weather", weather), ("everybody alone", None)):
            years = value.bad_years(q[who], owed[who], w, times=4000 if len(q) > 5000 else 500) / owed[who].sum()
            lost[f"{name}, {sky}"] = {
                "mean": float(years.mean()),
                "sd": float(years.std()),
                "1 in 100": float(np.quantile(years, 0.99)),
                "1 in 1000": float(np.quantile(years, 0.999)),
            }
            if name == "the approved":
                keep(years.astype(np.float32), f"years_{'together' if w else 'alone'}")
    note("bad years, loss per unit lent", lost)


# ---- watch, plan, evals ------------------------------------------------------------------------------------------------


def watch() -> None:
    p, d = Parts(), load("decisions")
    table(monitor.ageing(clock_loans(p, np.concatenate([p.learn, p.watch]), 120_000)), "ageing")
    rows = [
        {"question": q, "psi": monitor.psi(p.x[p.learn, j], p.x[p.exam, j])} for j, q in enumerate(features.ALLOWED)
    ]
    table(pd.DataFrame(rows).sort_values("psi", ascending=False), "psi")
    q, bad, e = d["pd"].to_numpy(), p.bad[p.exam], load("ensemble_fair")
    # drills: a change that I make myself, to see whether the alarm rings. Nothing of this has happened
    drills = [
        {
            "drill": "Nothing has changed (the exam)",
            "psi of the PD": monitor.psi(e.pd(p.x[p.tune]), q),
            "z of the defaults": monitor.surprise(q, bad),
        }
    ]
    rng = np.random.default_rng(settings.SEED)
    x = p.x[p.exam].copy()
    scores = [features.ALLOWED.index(n) for n in features.TOPICS["Your credit bureau scores"]]
    x[:, scores] = np.clip(x[:, scores] - 0.05, 0, 1)
    drills.append(
        {
            "drill": "All bureau scores fall by 0.05",
            "psi of the PD": monitor.psi(q, e.pd(x)),
            "z of the defaults": monitor.surprise(e.pd(x), bad),
        }
    )
    young = rng.choice(len(q), len(q), p=(w := np.where(p.all["p_age"].to_numpy()[p.exam] < 30, 3.0, 1.0)) / w.sum())
    drills.append(
        {
            "drill": "Three times as many applicants under 30",
            "psi of the PD": monitor.psi(q, q[young]),
            "z of the defaults": monitor.surprise(q[young], bad[young]),
        }
    )
    worse = bad | (rng.random(len(bad)) < 0.02)
    drills.append(
        {
            "drill": "Two more in a hundred default, whoever they are",
            "psi of the PD": 0.0,
            "z of the defaults": monitor.surprise(q, worse),
        }
    )
    table(pd.DataFrame(drills).assign(verdict=lambda t: [monitor.verdict(z) for z in t["z of the defaults"]]), "drills")


def plan() -> None:
    d, s = load("decisions"), load("scores")
    yes = d["yes"].to_numpy(bool)
    p = Parts()
    card = s["card"] <= np.quantile(s["card"], yes.mean())
    note("ab test", ab_test.plan(card, yes, p.bad[p.exam]))


STEPS = {
    "read": read,
    "tune": tune,
    "learn": learn,
    "wind": wind,
    "help": help_,
    "calibrate": calibrate,
    "decide": decide,
    "threshold": threshold_,
    "patterns": patterns_,
    "explain": explain_,
    "clocks": clocks,
    "watch": watch,
    "plan": plan,
    "evals": evals.run,
}


def run(step: str) -> None:
    started = time.perf_counter()
    STEPS[step]()
    log.info("%s: done in %.0f s", step, time.perf_counter() - started)
