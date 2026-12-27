"""Why the model thinks so. Three views from far away, one from close up, and a letter.

    partial dependence   move one answer of everybody and watch the average risk: the shape of what the model has learnt
    risk map             the same for two answers at once, with the places where nobody lives and the line where a yes becomes a no
    ICE                  the same for one person at a time, so that an average can't hide two opposite stories
    ALE                  the same shape from small local steps, which doesn't invent people who can't exist when answers hang together
    permutation          shuffle one answer on the exam and see how much of the ranking is lost: what the model would miss
    SHAP                 for one person: how much each answer has moved the score away from the usual. The parts add up exactly

The voice of the ensemble is a sum over the three forests, so the SHAP values of the whole are the same weighted sum of the parts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import Pool
from sklearn.metrics import roc_auc_score

from . import features, settings
from .features import ALLOWED, TOPICS
from .forests import Ensemble

SHAPES = [
    "scores",
    "length",
    "goods",
    "years_in_job",
    "burden",
    "refused_share",
    "instalment_to_usual",
    "years_same_id",
    "enquiries_year",
]
ALONE = [
    "credit_to_instalment",
    "goods_to_credit",
    "years_in_job",
    "burden",
    "refused_share",
    "years_same_id",
]  # single columns, to compare with ALE
COLUMN = {
    "scores": "score_mean",
    "length": "credit_to_instalment",
    "goods": "goods_to_credit",
}  # where the people themselves stand


def shap_values(e: Ensemble, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """people x answers, and the starting point. Together they give the score of the team, exactly."""
    parts, start = np.zeros((len(x), x.shape[1])), np.full(len(x), -e.b @ e.mean)
    for weight, (name, m) in zip(e.b, e.members.items()):
        if name == "Random forest":
            t = shap.TreeExplainer(m.model)
            v, base = t.shap_values(x, check_additivity=False), float(np.ravel(t.expected_value)[0])
        elif name == "XGBoost":
            all_ = m.model.predict(xgb.DMatrix(x, nthread=settings.WORKERS), pred_contribs=True)
            v, base = all_[:, :-1], all_[:, -1]
        else:
            all_ = np.asarray(m.model.get_feature_importance(Pool(x), type="ShapValues", thread_count=settings.WORKERS))
            v, base = all_[:, :-1], all_[:, -1]
        parts += weight * v
        start = start + weight * base
    return parts, start


def grid(x: np.ndarray, name: str, points: int = 30) -> np.ndarray:
    v = x[:, ALLOWED.index(COLUMN.get(name, name))]
    return np.unique(np.nanquantile(v, np.linspace(0.01, 0.99, points)).round(6))


def ice(e, x: np.ndarray, name: str, at: np.ndarray) -> np.ndarray:
    """people x grid: the PD of everybody if this one answer were another. The mean over the people is the partial dependence."""
    return e.pd(np.concatenate([features.move(x, **{name: v}) for v in at])).reshape(len(at), len(x)).T


def partial_dependence(
    e, x: np.ndarray, names: list[str] | None = None, points: int = 30
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows, curves = [], {}
    for name in names or SHAPES:
        at = grid(x, name, points)
        c = ice(e, x, name, at)
        curves[name] = c
        rows.append(
            pd.DataFrame(
                {
                    "question": name,
                    "at": at,
                    "pd": c.mean(axis=0),
                    "low": np.quantile(c, 0.1, axis=0),
                    "high": np.quantile(c, 0.9, axis=0),
                }
            )
        )
    return pd.concat(rows, ignore_index=True), curves


MAPS = {  # two answers at once: (first, where, second, where), in the words of features.move
    "scores and length": ("length", np.linspace(5, 45, 33), "scores", np.linspace(0.08, 0.78, 29)),
    "goods and length": ("length", np.linspace(5, 45, 17), "goods", np.linspace(0.65, 1.1, 15)),
    "scores and job": ("years_in_job", np.linspace(0, 20, 17), "scores", np.linspace(0.08, 0.78, 15)),
    "scores and refusals": ("refused_share", np.linspace(0, 0.8, 17), "scores", np.linspace(0.08, 0.78, 15)),
}


def risk_map(e, x: np.ndarray, name: str, limit: np.ndarray | None = None) -> pd.DataFrame:
    """Partial dependence of two answers, as a map: for every place the mean risk of all these people if they stood there, how many of them
    would get a yes, and how many people really live nearby. A model has an opinion about empty places too, and one shouldn't believe it."""
    first, a, second, b = MAPS[name]
    people = x[:, [ALLOWED.index(COLUMN.get(n, n)) for n in (first, second)]]
    wide = 0.45 * np.nanstd(people, axis=0)  # a soft circle around each place
    rows = []
    for u in a:
        moved = np.concatenate([features.move(x, **{first: u, second: v}) for v in b])
        risk = e.pd(moved).reshape(len(b), len(x))
        near = np.exp(-0.5 * (((people[:, 0] - u) / wide[0]) ** 2 + ((people[:, 1] - b[:, None]) / wide[1]) ** 2))
        yes = (risk <= limit(u)[None, :]).mean(axis=1) if limit is not None else np.nan
        rows.append(
            pd.DataFrame(
                {
                    "map": name,
                    "first": u,
                    "second": b,
                    "pd": risk.mean(axis=1),
                    "yes": yes,
                    "people": np.nanmean(near, axis=1),
                }
            )
        )
    t = pd.concat(rows, ignore_index=True)
    return t.assign(people=t["people"] / t["people"].max())


def interaction(t: pd.DataFrame) -> float:
    """Friedman's H for one map: how much of the shape can't be written as a sum of two curves. 0 is nothing, and people count where they live."""
    z, w = (t.pivot(index="second", columns="first", values=c).to_numpy() for c in ("pd", "people"))
    w = w / w.sum()
    mean = (w * z).sum()
    rows, cols = np.zeros((len(z), 1)), np.zeros((1, z.shape[1]))
    for _ in range(100):  # the best sum of two curves, with weights, by backfitting
        rows = ((z - mean - cols) * w).sum(axis=1, keepdims=True) / w.sum(axis=1, keepdims=True)
        cols = ((z - mean - rows) * w).sum(axis=0, keepdims=True) / w.sum(axis=0, keepdims=True)
    return float(np.sqrt((w * (z - mean - rows - cols) ** 2).sum() / (w * (z - mean) ** 2).sum()))


def ale(e, x: np.ndarray, name: str, bins: int = 20) -> pd.DataFrame:
    """Accumulated local effects: everybody is moved only to the two edges of their own bin."""
    j = ALLOWED.index(name)
    known = x[~np.isnan(x[:, j])]
    edges = np.unique(np.quantile(known[:, j], np.linspace(0, 1, bins + 1)))
    at = np.clip(np.searchsorted(edges, known[:, j], side="left"), 1, len(edges) - 1)
    low, high = known.copy(), known.copy()
    low[:, j], high[:, j] = edges[at - 1], edges[at]
    step = pd.Series(e.pd(high) - e.pd(low)).groupby(at).mean().reindex(range(1, len(edges)), fill_value=0.0)
    total = np.concatenate([[0], step.cumsum()])
    size = np.bincount(at, minlength=len(edges))[1:]
    return pd.DataFrame(
        {"question": name, "at": edges, "effect": total - ((total[1:] + total[:-1]) / 2 @ size) / size.sum()}
    )


def permutation(
    e, x: np.ndarray, bad: np.ndarray, groups: dict[str, list[str]] | None = None, times: int = 3
) -> pd.DataFrame:
    """What the ranking loses when an answer (or a whole topic) is shuffled among the people.

    Alone, twins hide each other, so topics are shuffled together."""
    rng, base = np.random.default_rng(settings.SEED), roc_auc_score(bad, e.score(x))
    rows = []
    for name, members in (groups or {n: [n] for n in ALLOWED}).items():
        cols, lost = [ALLOWED.index(n) for n in members], []
        for _ in range(times):
            other = x.copy()
            other[:, cols] = x[rng.permutation(len(x))][:, cols]
            lost.append(base - roc_auc_score(bad, e.score(other)))
        rows.append({"name": name, "auc_lost": np.mean(lost), "sd": np.std(lost)})
    return pd.DataFrame(rows).sort_values("auc_lost", ascending=False, ignore_index=True)


# ---- the letter ------------------------------------------------------------------------------------------------------


@dataclass
class Letter:
    """Up to four main reasons of a refusal, as American credit law (Regulation B) asks for: the ones that really counted, and specific.

    A reason is a topic whose answers have moved this person further from a yes than the same answers move the usual approved customer.
    """

    usual: np.ndarray  # mean SHAP values of the approved, one for each answer
    most: int = 4
    least: float = 0.05  # points of the score. What moves less isn't a main reason

    def by_topic(self, values: np.ndarray) -> pd.DataFrame:
        away = values - self.usual
        return pd.DataFrame({t: away[:, [ALLOWED.index(n) for n in names]].sum(axis=1) for t, names in TOPICS.items()})

    def reasons(self, values: np.ndarray) -> list[list[tuple[str, float]]]:
        table = self.by_topic(values)
        words, v = np.array(table.columns), table.to_numpy()
        order = np.argsort(-v, axis=1)[:, : self.most]
        return [[(str(words[j]), float(v[i, j])) for j in order[i] if v[i, j] > self.least] for i in range(len(v))]


def without_reasons(
    e: Ensemble, x: np.ndarray, reasons: list[list[tuple[str, float]]], usual_answers: np.ndarray
) -> np.ndarray:
    """The test of the letter: give these people the usual answers of the approved in the topics that the letter names. What would their PD be?"""
    other = x.copy()
    for i, r in enumerate(reasons):
        cols = [ALLOWED.index(n) for topic, _ in r for n in TOPICS[topic]]
        other[i, cols] = usual_answers[cols]
    return e.pd(other)
