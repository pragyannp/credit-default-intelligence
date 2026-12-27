"""Packs a small copy of the finished desk for the website.   python scripts/export_for_website.py <lending-data.js> [<answers.json>]

The copy decides in the visitor's own browser, so that nobody's answers ever leave their computer. The page asks 13 questions instead of
58, so each of the three forests gets a pupil: a small XGBoost model that has learnt to give the same score from these 13. The two clocks,
the weather and the prices are the real ones. The file holds trees, curves and tables, and no row of any customer.

The second file is for a test: invented applicants with the answers that this program gives, which the page has to give as well.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from credit_intelligence import calibration, features, forests, hazard, pipeline, settings, value

COLUMNS = [
    "credit",
    "instalment",
    "credit_to_instalment",
    "goods_to_credit",
    "income",
    "credit_to_income",
    "instalment_to_income",
    "burden",
    "instalments_running",
    "score_1",
    "score_2",
    "score_3",
    "score_mean",
    "score_low",
    "score_high",
    "years_in_job",
    "years_same_id",
    "enquiries_year",
    "earlier_refused",
    "refused_share",
    "earlier_approved",
]
DIRECTIONS = [features.QUESTIONS[c][0] for c in COLUMNS]
MONTHS = list(range(6, 61, 6))
CREDITS = [100_000, 300_000, 600_000, 1_000_000, 1_500_000]
USUAL = {
    "credit": 500_000,
    "months": 36,
    "goods": 0.9,
    "income": 150_000,
    "running": 0,
    "s1": None,
    "s2": 0.55,
    "s3": 0.5,
    "job": 4,
    "id": 8,
    "asked": 2,
    "refused": 0,
    "loans": 3,
}
ASK = {  # question of the page: (where its curve is drawn)
    "months": [6, 12, 18, 24, 30, 36, 42, 48, 54, 60],
    "credit": np.linspace(50_000, 1_500_000, 13),
    "goods": np.linspace(0.6, 1.1, 11),
    "income": np.linspace(40_000, 400_000, 13),
    "running": np.linspace(0, 60_000, 11),
    "scores": np.linspace(0.05, 0.78, 15),
    "s2": np.linspace(0.02, 0.8, 14),
    "s3": np.linspace(0.02, 0.85, 14),
    "job": np.linspace(0, 25, 11),
    "id": np.linspace(0, 14, 8),
    "asked": np.arange(0, 9),
    "refused": np.arange(0, 9),
    "loans": np.arange(0, 11),
}


MEANT = {
    "credit": "credit",
    "goods": "goods_to_credit",
    "income": "income",
    "running": "instalments_running",
    "s1": "score_1",
    "s2": "score_2",
    "s3": "score_3",
    "job": "years_in_job",
    "id": "years_same_id",
    "asked": "enquiries_year",
    "refused": "earlier_refused",
    "loans": "earlier_approved",
}
NOTE = "/* What the small copy of the lending desk has learnt. Written by scripts/export_for_website.py of the project; no customer is in here. */\n"


def short(v: float, digits: int = 5) -> float | int:
    v = float(f"{v:.{digits}g}")
    return int(v) if v == int(v) else v


def derive(z: pd.DataFrame) -> pd.DataFrame:
    """The answers of the page in the words of the model. The page does exactly the same sums."""
    s = z[["score_1", "score_2", "score_3"]]
    applied = z["earlier_refused"] + z["earlier_approved"]
    return z.assign(
        credit_to_instalment=z["credit"] / z["instalment"],
        credit_to_income=z["credit"] / z["income"],
        instalment_to_income=z["instalment"] / z["income"],
        burden=(z["instalment"] + z["instalments_running"]) / z["income"],
        score_mean=s.mean(axis=1),
        score_low=s.min(axis=1),
        score_high=s.max(axis=1),
        refused_share=np.where(applied > 0, z["earlier_refused"] / np.maximum(applied, 1), np.nan),
    )[COLUMNS].astype(np.float32)


def cut(node: dict):
    """[column, limit, below, not below or missing, 1 if missing goes left, share of the people that goes left], or a leaf in ten-thousandths."""
    if "leaf" in node:
        return round(node["leaf"] * 1e4)
    child = {c["nodeid"]: c for c in node["children"]}
    a, b = child[node["yes"]], child[node["no"]]
    return [
        int(node["split"][1:]),
        short(node["split_condition"], 6),
        cut(a),
        cut(b),
        int(node["missing"] == node["yes"]),
        round(a["cover"] / (a["cover"] + b["cover"]), 3),
    ]


def drop(t, x) -> float:
    while isinstance(t, list):
        v = x[t[0]]
        t = t[2] if (t[4] if np.isnan(v) else v < t[1]) else t[3]
    return t


def score(trees: list, base: float, x: np.ndarray) -> np.ndarray:
    return np.array([base + sum(drop(t, r) for t in trees) / 1e4 for r in x])


def evals() -> list[list]:
    """The evals in the words of the page: [name, value, passed]."""
    names = {
        "Protected answers among the inputs": ("Asks for nothing protected", lambda v: f"{v:.0f} answers"),
        "Men approved as often as women (four fifths)": ("Men hear yes as often as women", "{:.0%}".format),
        "People under 30 approved as often as older ones": ("So do people under 30", "{:.0%}".format),
        "Good customers: men approved as often as women": ("Good customers have equal chances", "{:.0%}".format),
        "Refused people who get at least one specific reason": ("Every no comes with a reason", "{:.0%}".format),
        "Refused who would get a yes without the named reasons": ("And these are the real ones", "{:.0%}".format),
        "Catches more defaults than the scorecard (low end, share)": (
            "Beats the old scorecard, at least by",
            lambda v: f"{100 * v:+.1f} points",
        ),
        "Promised and real risk apart (calibration error)": (
            "Keeps its promises within",
            lambda v: f"{100 * v:.1f} points",
        ),
        "Applications that a person has to look at": ("Leaves few cases to a person", "{:.0%}".format),
    }
    t = pd.read_csv(settings.REPORTS / "evals.csv").set_index("eval")
    return [[words, say(t.loc[n, "value"]), bool(t.loc[n, "passed"])] for n, (words, say) in names.items()]


class Copy:
    """The small copy of the desk: one short XGBoost per forest learns that forest's score from the questions of the page, and a bent line of its
    own turns the vote of the three into a probability. The line is fitted on real outcomes of the tuning part, as the big one is."""

    def __init__(self, p: pipeline.Parts, desk, z: np.ndarray) -> None:
        e = desk.ensemble
        self.voice = e.voice
        teach = np.sort(np.random.default_rng(settings.SEED).choice(p.learn, min(120_000, len(p.learn)), replace=False))
        goal, seen = ((e.scores(p.x[at]) - e.mean) / e.sd for at in (teach, p.watch))
        self.models, self.agree = {}, {}
        for j, name in enumerate(e.members):
            options = {
                "objective": "reg:squarederror",
                "eta": 0.16,
                "max_depth": 4,
                "min_child_weight": 80,
                "reg_lambda": 4.0,
                "colsample_bytree": 0.6,
                "base_score": 0.0,
                "seed": settings.SEED + j,
                "tree_method": "hist",
                "nthread": settings.WORKERS,
                "monotone_constraints": "(" + ",".join(map(str, DIRECTIONS)) + ")",
            }
            m = self.models[name] = xgb.train(options, xgb.DMatrix(z[teach], goal[:, j]), 60)
            self.agree[name] = float(np.corrcoef(m.predict(xgb.DMatrix(z[p.watch])), seen[:, j])[0, 1])
        self.trees = {
            n: [cut(json.loads(t)) for t in m.get_dump(dump_format="json", with_stats=True)]
            for n, m in self.models.items()
        }
        s, bad = self.scores(z[p.tune]), p.bad[p.tune]
        self.middle, self.wide = float((s @ self.voice).mean()), float((s @ self.voice).std())
        self.line = forests.Line().fit(self.team(s), bad)
        self.middles, self.wides = s.mean(axis=0), s.std(axis=0)
        self.own = [forests.Line().fit((s[:, j] - self.middles[j]) / self.wides[j], bad) for j in range(3)]

    def scores(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([m.predict(xgb.DMatrix(x)) for m in self.models.values()]).astype(float)

    def team(self, s: np.ndarray) -> np.ndarray:
        return (s @ self.voice - self.middle) / self.wide

    def risk(self, x: np.ndarray) -> np.ndarray:
        return self.line(self.team(self.scores(x)))

    def shap(self, x: np.ndarray) -> np.ndarray:
        """What each answer adds to the score of the team. Shapley values of a weighted sum are the weighted sum of the Shapley values."""
        return (
            sum(
                v * m.predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
                for v, m in zip(self.voice, self.models.values())
            )
            / self.wide
        )

    def packed(self) -> list[dict]:
        return [
            {
                "name": n,
                "trees": t,
                "voice": self.voice[j],
                "middle": short(self.middles[j], 7),
                "wide": short(self.wides[j], 7),
                "line": knees(self.own[j]),
            }
            for j, (n, t) in enumerate(self.trees.items())
        ]


def knees(line: forests.Line) -> list:
    return [short(line.b0, 7), *[short(v, 7) for v in line.slopes]]


def early_clock(p: pipeline.Parts, desk) -> tuple[list[float], list]:
    """The monthly rate the old lender asked for each length, and the chance of an early end in every month, for five amounts."""
    lives = hazard.with_rate(pipeline.clock_loans(p, p.learn, 60_000)).query("cash == 1")
    asked = (
        pd.Series([lives.loc[(lives["planned"] - n).abs() <= 3, "rate"].median() for n in MONTHS])
        .interpolate(limit_direction="both")
        .tolist()
    )
    clock = []
    for n, r in zip(MONTHS, asked):
        amounts = np.array(CREDITS, float)
        loans = value.as_loans(amounts, instalment(amounts, r, n), np.full(5, n), desk.usual_loan)
        clock.append([[short(v, 3) for v in row[: n - 1]] for row in desk.early.hazard(loans)])
    return asked, clock


def instalment(credit, rate, months):
    return credit * rate / (1 - (1 + rate) ** -months)


def dependence(copy: Copy, desk, people: pd.DataFrame, asked: list[float]) -> dict:
    """Partial dependence of the small copy: everybody gets the same answer to one question of the page. Only means and ranges leave this program."""
    months = desk.term.months(people["credit"], people["instalment"]).astype(float)
    curves = {}
    for q, grid in ASK.items():
        rows = []
        for v in grid:
            f = people.copy()
            if q in ("months", "credit"):
                n = np.full(len(f), float(v)) if q == "months" else months
                f["credit"] = f["credit"] if q == "months" else float(v)
                f["instalment"] = instalment(f["credit"], np.interp(n, MONTHS, asked), n)
            elif q == "scores":  # all bureau scores that are known
                known = ["score_1", "score_2", "score_3"]
                f[known] = f[known].where(f[known].isna(), float(v))
            else:
                f[MEANT[q]] = float(v)
            y = copy.risk(derive(f).to_numpy())
            rows.append([y.mean(), *np.quantile(y, [0.1, 0.9])])
        mean, low, high = ([short(v, 3) for v in col] for col in zip(*rows))
        curves[q] = {"at": [short(v) for v in grid], "mean": mean, "low": low, "high": high}
    return curves


def risk_map() -> dict:
    """The map of the full desk for the slide: length of the loan and bureau scores."""
    t = (
        pd.read_csv(settings.REPORTS / "risk_maps.csv")
        .query("map == 'scores and length'")
        .sort_values(["second", "first"])
    )
    out = {
        "nx": int(t["first"].nunique()),
        "ny": int(t["second"].nunique()),
        "x": [short(t["first"].min()), short(t["first"].max())],
        "y": [short(t["second"].min()), short(t["second"].max())],
    }
    return out | {
        "risk": [short(v, 3) for v in t["pd"]],
        "yes": [round(v, 2) for v in t["yes"]],
        "people": [round(v, 2) for v in t["people"]],
    }


def thresholds(told: dict) -> dict:
    """The value of every threshold on the exam, and the candidates that the tuning part had chosen."""
    t = pd.read_csv(settings.REPORTS / "threshold_curve.csv").query("part == 'exam' and cut <= 0.5")
    out = {
        n: [short(v, 4) for v in t[c]]
        for n, c in (("at", "cut"), ("value", "came"), ("approved", "approved"), ("caught", "caught"))
    }
    good, bad = told["threshold"]["loan at the border: brings when good, costs when bad"]
    return out | {
        "picks": {k: short(v, 3) for k, v in told["threshold"]["cuts"].items()},
        "good": short(good, 3),
        "bad": short(bad, 3),
    }


def fairness(told: dict) -> dict:
    t = pd.read_csv(settings.REPORTS / "price_of_fairness_groups.csv")
    rows = [
        [
            r["mu"],
            r["share"],
            r["group"],
            short(r["approved"], 4),
            short(r["good ones approved"], 4),
            short(r["bad"], 3),
            int(r["people"]),
        ]
        for _, r in t.iterrows()
    ]
    first = t.groupby(["mu", "share"], as_index=False).first()
    everybody = [
        [r["mu"], r["share"], short(r["auc"], 4), short(r["caught"], 3), short(r["bad among approved"], 3)]
        for _, r in first.iterrows()
    ]
    return {
        "mu": sorted(t["mu"].unique().tolist()),
        "share": sorted(t["share"].unique().tolist()),
        "chosen": told["fairness term"],
        "rows": rows,
        "all": everybody,
    }


def main(out: Path, answers: Path | None = None) -> None:
    p, desk, d = pipeline.Parts(), pipeline.load("desk"), pipeline.load("decisions")
    told = json.loads((settings.REPORTS / "metrics.json").read_text(encoding="utf-8"))
    c = p.all.copy()
    c["instalment"] = c["instalment"].fillna(c["credit"] / 20)
    for n in ("instalments_running", "earlier_refused", "earlier_approved", "enquiries_year"):
        c[n] = c[n].fillna(0)
    z = derive(c).to_numpy()
    copy = Copy(p, desk, z)
    small, bad = copy.risk(z[p.exam]), p.bad[p.exam]
    quality = {
        "auc": roc_auc_score(bad, small),
        "auc of the desk": roc_auc_score(bad, d["pd"]),
        "calibration error": calibration.error(small, bad),
        "agrees": float(np.corrcoef(pd.Series(small).rank(), d["pd"].rank())[0, 1]),
    }
    print(
        "the small copy:", {k: round(v, 4) for k, v in quality.items()}, {n: round(v, 3) for n, v in copy.agree.items()}
    )

    asked, clock = early_clock(p, desk)
    some = np.sort(np.random.default_rng(1).choice(p.exam, min(1500, len(p.exam)), replace=False))
    approved = p.exam[d["yes"].to_numpy(bool)]
    usual = np.median(
        np.nan_to_num(z[approved], nan=-1), axis=0
    )  # the usual approved customer, and what each answer adds for them
    topics = {t: [COLUMNS.index(n) for n in names if n in COLUMNS] for t, names in features.TOPICS.items()}
    trials = pd.read_csv(settings.REPORTS / "tuning.csv")
    reliability = pd.read_csv(settings.REPORTS / "calibration_curves.csv").query("ensemble == 'fair'")
    importance = pd.read_csv(settings.REPORTS / "permutation_topics.csv")
    trap = told["the smote trap"] | {"honest": told["f2"]["plain"]["f2"]}
    pack = {
        "columns": COLUMNS,
        "pupils": copy.packed(),
        "voice": [short(copy.middle, 7), short(copy.wide, 7)],
        "line": knees(copy.line),
        "months": MONTHS,
        "credits": CREDITS,
        "asked": [short(v, 6) for v in asked],
        "clock": clock,
        "weather": [desk.weather.kappa, desk.weather.sigma],
        "window": settings.WINDOW,
        "loss": desk.loss,
        "funding": desk.funding,
        "cap": desk.cap,
        "curves": dependence(copy, desk, c.iloc[some].reset_index(drop=True), asked),
        "usual": USUAL,
        "typical": [short(v, 4) for v in usual],
        "approved": [short(v, 4) for v in copy.shap(z[approved][:8000]).mean(axis=0)],
        "topics": {t: i for t, i in topics.items() if i},
        "map": risk_map(),
        "cut": thresholds(told),
        "importance": [[r["name"], short(r["auc_lost"], 3)] for _, r in importance.iterrows()],
        "fair": fairness(told),
        "trials": [
            [r["forest"], int(r["round"]), int(r["rows"]), int(r["trial"]), short(r["log_loss"], 5), int(r["by hand"])]
            for _, r in trials.iterrows()
        ],
        "reliability": {
            w: [[short(r["promised"], 3), short(r["came"], 3)] for _, r in t.iterrows()]
            for w, t in reliability.groupby("way")
        },
        "quality": {k: short(v, 4) for k, v in quality.items()},
        "trap": {k: short(v, 3) for k, v in trap.items()},
        "evals": evals(),
        "test": {k: short(v, 4) for k, v in told["ab test"].items()},
    }
    text = NOTE + "window.PNP_LENDDATA=" + json.dumps(pack, separators=(",", ":")) + ";\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{out}: {len(text) / 1024:.0f} KB")
    if answers:
        answers.write_text(json.dumps(invented(copy, desk, asked, clock)), encoding="utf-8")


def invented(copy: Copy, desk, asked: list[float], clock: list, people: int = 200) -> list[dict]:
    """Invented applicants with the answers of this program, to check that the page gives the same ones."""
    rng, tests = np.random.default_rng(5), []
    maybe = lambda chance, high: None if rng.random() < chance else round(rng.uniform(0.02, high), 2)
    for _ in range(people):
        n = int(rng.choice(MONTHS))
        a = {
            "credit": float(rng.integers(10, 300) * 5000),
            "months": n,
            "goods": round(rng.uniform(0.6, 1.1), 2),
            "income": float(rng.integers(8, 80) * 5000),
            "running": float(rng.choice([0, rng.integers(1, 12) * 5000])),
            "s1": maybe(0.5, 0.9),
            "s2": maybe(0.1, 0.8),
            "s3": maybe(0.2, 0.85),
            "job": float(rng.integers(0, 30)),
            "id": float(rng.integers(0, 14)),
            "asked": int(rng.integers(0, 8)),
            "refused": int(rng.integers(0, 7)),
            "loans": int(rng.integers(0, 10)),
        }
        k = MONTHS.index(n)
        f = pd.DataFrame([{MEANT[q]: v for q, v in a.items() if q != "months"}]).astype(float)
        f["instalment"] = instalment(f["credit"], asked[k], n)
        x = derive(f).to_numpy()
        s = np.array([score(t, 0.0, x)[0] for t in copy.trees.values()])
        risk = float(copy.line(np.array([copy.team(s)]))[0])
        each = [float(copy.own[j](np.array([(s[j] - copy.middles[j]) / copy.wides[j]]))[0]) for j in range(3)]
        loan = value.as_loans(f["credit"].to_numpy(), f["instalment"].to_numpy(), np.array([n]), desk.usual_loan)
        h = np.zeros((1, n))
        h[0, : n - 1] = [np.interp(a["credit"], CREDITS, [clock[k][i][m] for i in range(5)]) for m in range(n - 1)]
        rate = 12 * float(desk.valuation.fair_rate(np.array([risk]), loan, h)[0])
        tests.append(
            {
                "ask": a,
                "pd": risk,
                "each": each,
                "limit": float(desk.limit(loan, h)[0]),
                "fair": rate,
                "shap": [round(float(v), 5) for v in copy.shap(x)[0]],
            }
        )
    return tests


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
