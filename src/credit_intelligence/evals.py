"""The evals: what the desk must show before it may answer anybody, and what it must keep showing after.

They read the tables in reports/ and need neither the data nor a trained model, so that they run in a second and on every change of the
code. A failed eval says what happens next:

    release    the new desk stays in the drawer, and the scorecard stays in use
    law        the same, and nobody may overrule it
    letter     the desk may decide, but the letters have to be written by a person
    clock      the clocks have to be wound up again: learn from newer loans

I set the limits after I had seen the first results. For this desk they are therefore a description, and only for the next one are they an exam.
The one about the cut is an exception, since I wrote it down before I had computed any threshold.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import settings
from .features import ALLOWED

DESK = "The desk"
LEVEL = 0.01  # promised and real shares of defaults may lie one point apart, on average
PERSON = 0.10  # nobody can look at more than one application in ten
CUT = 0.95  # a cut that earns much less than the best one was found by luck
FAITHFUL = 0.5  # half of the refused would get a yes if the named reasons were gone
FEWEST = 1000  # people. Smaller groups say more about luck than about the desk


def before(reports: Path) -> pd.DataFrame:
    """The evals before a release."""
    told = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    groups = pd.read_csv(reports / "groups.csv")
    mine = groups[(groups["rule"] == DESK) & (groups["people"] >= FEWEST)]
    worst = lambda q, c: float((g := mine[mine["question"] == q][c]).min() / g.max())
    rules = pd.read_csv(reports / "rules.csv").set_index("rule")
    desk = rules.loc[next(r for r in rules.index if r.startswith(DESK))]
    verdicts = pd.read_csv(reports / "verdicts.csv").set_index("verdict")
    level = pd.read_csv(reports / "calibration.csv").set_index(["ensemble", "way"])
    gain, letters = told["against the scorecard"]["three fair forests"], told["letters"]
    rows = [
        ("Protected answers among the inputs", float(sum(n.startswith("p_") for n in ALLOWED)), "<=", 0.0, "law"),
        ("Men approved as often as women (four fifths)", worst("gender", "approved"), ">=", settings.FAIR, "law"),
        (
            "Good customers: men approved as often as women",
            worst("gender", "good ones approved"),
            ">=",
            settings.FAIR,
            "law",
        ),
        ("People under 30 approved as often as older ones", desk["under 30 to others"], ">=", settings.FAIR, "law"),
        (
            "Every family status approved as often as the best one",
            worst("family", "approved"),
            ">=",
            settings.FAIR,
            "law",
        ),
        ("Refused people who get at least one specific reason", letters["with at least one reason"], ">=", 1.0, "law"),
        (
            "Reasons and score differ by at most",
            letters["largest gap between the sum of reasons and the score"],
            "<=",
            0.001,
            "letter",
        ),
        (
            "Refused who would get a yes without the named reasons",
            letters["would get a yes without the named reasons"],
            ">=",
            FAITHFUL,
            "letter",
        ),
        ("Catches more defaults than the scorecard (low end, share)", gain["caught"][1], ">=", 0.0, "release"),
        ("Ranks better than the scorecard (low end, AUC)", gain["auc"][1], ">=", 0.0, "release"),
        (
            "Promised and real risk apart (calibration error)",
            level.loc[("fair", "Bent line"), "calibration error"],
            "<=",
            LEVEL,
            "release",
        ),
        (
            "Value of the cut found on the tuning part over the best one possible on the exam",
            told["threshold"]["share of the best possible value on the exam"],
            ">=",
            CUT,
            "release",
        ),
        ("Applications that a person has to look at", verdicts.loc["a person looks", "share"], "<=", PERSON, "release"),
    ]
    return _judge(rows)


def after(reports: Path) -> pd.DataFrame:
    """The evals of the clocks, on dates that came later or that they had never seen."""
    games = pd.read_csv(reports / "martingale_groups.csv")
    all_ = games[(games["loans"] == "All") & (games["clock"] == "with the calendar")].iloc[0]
    ageing = pd.read_csv(reports / "ageing.csv")
    fresh = ageing[ageing["clock"] != "wound up once"].iloc[-1]
    return _judge(
        [
            (
                "Early ends that came over early ends expected, loans never seen",
                abs(all_["ended"] / all_["expected"] - 1),
                "<=",
                0.03,
                "clock",
            ),
            (
                "The same in the newest half-year, for a clock that learnt before it",
                abs(fresh["ratio"] - 1),
                "<=",
                0.10,
                "clock",
            ),
        ]
    )


def _judge(rows: list[tuple]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["eval", "value", "rule", "limit", "decides"])
    good = (out["value"] >= out["limit"]).where(out["rule"] == ">=", out["value"] <= out["limit"])
    out["passed"] = good.astype(bool)
    return out


def may_be_released(table: pd.DataFrame) -> bool:
    """False as soon as one eval that decides about the release, or one that the law asks for, has failed."""
    return bool(table.loc[table["decides"].isin(["release", "law"]), "passed"].all())


def run() -> pd.DataFrame:
    table = pd.concat([before(settings.REPORTS), after(settings.REPORTS)], ignore_index=True)
    table.to_csv(settings.REPORTS / "evals.csv", index=False, lineterminator="\n", float_format="%.6g")
    for row in table.itertuples():
        print(f"{'pass' if row.passed else 'FAIL'}  {row.eval}: {row.value:.4g} ({row.rule} {row.limit:g})")
    if not may_be_released(table):
        raise SystemExit("The desk may not be released.")
    return table
