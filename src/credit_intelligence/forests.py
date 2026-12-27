"""The centre: three forests that make different mistakes, and one voice for all three.

    Random forest   many deep trees, each on another sample, that vote            (bagging: takes the noise out)
    XGBoost         small trees, one after the other, each on what is still wrong  (boosting: takes the bias out)
    CatBoost        the same idea with symmetric trees and ordered boosting, which leaks less of the answer into the training

Every forest learns from the same soft labels (see fair.py), and the two boosted ones obey the directions of features.py. (A random forest
that has to obey them loses 0.014 of its AUC, so it may vote freely.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoost as Booster
from catboost import Pool
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from . import settings
from .features import ALLOWED, DIRECTIONS

NAMES = ("Random forest", "XGBoost", "CatBoost")


# What I had set by hand before the search. It stays as the first candidate, and tuning.py says whether the search has found something better.
BY_HAND = {
    "Random forest": {"min_samples_leaf": 25, "max_features": 0.2, "max_samples": 0.6, "max_leaf_nodes": 1000},
    "XGBoost": {
        "eta": 0.04,
        "max_depth": 5,
        "min_child_weight": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.4,
        "reg_lambda": 8.0,
    },
    "CatBoost": {"learning_rate": 0.06, "depth": 6, "l2_leaf_reg": 6.0, "rsm": 0.4},
}


def tuned(name: str) -> dict:
    """The winner of the search (python -m credit_intelligence tune), or the settings by hand if there hasn't been one."""
    path = settings.REPORTS / "options.json"
    return (json.loads(path.read_text(encoding="utf-8")) if path.exists() else BY_HAND)[name]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


@dataclass
class RandomForest:
    trees: int = 200
    options: dict = field(default_factory=lambda: tuned("Random forest"))
    model: RandomForestRegressor | None = None

    def fit(
        self,
        x: np.ndarray,
        label: np.ndarray,
        watch: tuple[np.ndarray, np.ndarray] | None = None,
        weight: np.ndarray | None = None,
    ) -> RandomForest:
        self.model = RandomForestRegressor(
            self.trees, n_jobs=settings.WORKERS, random_state=settings.SEED, **self.options
        )
        self.model.fit(x, label, sample_weight=weight)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """A forest votes in probabilities, so its score is one."""
        return self.model.predict(x)


@dataclass
class XGBoost:
    rounds: int = 1500
    options: dict = field(default_factory=lambda: tuned("XGBoost"))
    model: xgb.Booster | None = None

    def fit(
        self,
        x: np.ndarray,
        label: np.ndarray,
        watch: tuple[np.ndarray, np.ndarray] | None = None,
        weight: np.ndarray | None = None,
    ) -> XGBoost:
        directions = (
            {"monotone_constraints": "(" + ",".join(map(str, DIRECTIONS)) + ")"}
            if x.shape[1] == len(DIRECTIONS)
            else {}
        )
        d = xgb.DMatrix(x, label, weight=weight, nthread=settings.WORKERS)
        stop = (
            {"evals": [(xgb.DMatrix(*watch, nthread=settings.WORKERS), "tune")], "early_stopping_rounds": 60}
            if watch
            else {}
        )
        self.model = xgb.train(
            {
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "nthread": settings.WORKERS,
                "seed": settings.SEED,
                **directions,
                **self.options,
            },
            d,
            self.rounds,
            verbose_eval=False,
            **stop,
        )
        if watch:
            self.model = self.model[: self.model.best_iteration + 1]
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """Boosting adds up log-odds, so its score is one of those."""
        return self.model.predict(xgb.DMatrix(x, nthread=settings.WORKERS), output_margin=True).astype(float)

    def size(self) -> int:
        return self.model.num_boosted_rounds()


@dataclass
class CatBoost:
    rounds: int = 2000
    options: dict = field(default_factory=lambda: tuned("CatBoost"))
    model: Booster | None = None

    def fit(
        self,
        x: np.ndarray,
        label: np.ndarray,
        watch: tuple[np.ndarray, np.ndarray] | None = None,
        weight: np.ndarray | None = None,
    ) -> CatBoost:
        directions = {"monotone_constraints": DIRECTIONS} if x.shape[1] == len(DIRECTIONS) else {}
        self.model = Booster(
            {
                "loss_function": "CrossEntropy",
                "iterations": self.rounds,
                "random_seed": settings.SEED,
                "thread_count": settings.WORKERS,
                "verbose": False,
                "allow_writing_files": False,
                **directions,
                **self.options,
            }
        )
        self.model.fit(
            Pool(x, label, weight=weight),
            eval_set=Pool(*watch) if watch else None,
            early_stopping_rounds=60 if watch else None,
        )
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x, prediction_type="RawFormulaVal", thread_count=settings.WORKERS)

    def size(self) -> int:
        return self.model.tree_count_


VOICES = {
    "Random forest": 0.2,
    "XGBoost": 0.4,
    "CatBoost": 0.4,
}  # a first guess, until the tuning part has been heard (Ensemble.listen)
LEAST = 0.1  # every forest keeps at least a tenth of the say: without another opinion nobody would notice when the case is unclear


@dataclass
class Line:
    """From a score to a probability: a logistic regression whose line may bend twice, one standard deviation below and above the middle.

    A straight line (Platt) promises too much risk to the safest customers. The bent one keeps the order of the people and mends the level.
    With few people an end can tip over by chance. Then nobody knows its slope, and one straight line has to do.
    """

    at: tuple[float, float] = (-1.0, 1.0)
    b0: float = 0.0
    slopes: tuple[float, float, float] = (1.0, 1.0, 1.0)  # below, between, above

    def _bends(self, v: np.ndarray) -> np.ndarray:
        return np.column_stack([v, np.minimum(v - self.at[0], 0), np.maximum(v - self.at[1], 0)])

    def fit(self, v: np.ndarray, bad: np.ndarray) -> Line:
        r = LogisticRegression(C=1e6, max_iter=5000).fit(self._bends(v), bad)
        c = r.coef_[0]
        self.b0, self.slopes = float(r.intercept_[0]), (float(c[0] + c[1]), float(c[0]), float(c[0] + c[2]))
        if min(self.slopes) <= 0:
            r = LogisticRegression(C=1e6, max_iter=5000).fit(v[:, None], bad)
            self.b0, self.slopes = float(r.intercept_[0]), (float(r.coef_[0, 0]),) * 3
        if min(self.slopes) <= 0:
            raise ValueError("A higher score has to mean a higher risk.")
        return self

    def __call__(self, v: np.ndarray) -> np.ndarray:
        low, mid, high = self.slopes
        return sigmoid(self.b0 + self._bends(v) @ np.array([mid, low - mid, high - mid]))


@dataclass
class Ensemble:
    """score = sum over the forests of voice (s - mean) / sd, and PD = sigmoid(line(score)).

    The score is a plain sum, so the reasons of the three forests can be added up in the same way, and nothing gets lost (see explain.py).
    Each forest also keeps a PD of its own. When the three don't agree about a customer, a person should look.
    """

    members: dict = field(
        default_factory=lambda: {"Random forest": RandomForest(), "XGBoost": XGBoost(), "CatBoost": CatBoost()}
    )
    mean: np.ndarray | None = None
    sd: np.ndarray | None = None
    line: Line = field(default_factory=Line)
    own: list[Line] = field(default_factory=list)  # the line of every forest alone
    voice: np.ndarray | None = None  # how much each forest counts

    def fit(
        self,
        x: np.ndarray,
        label: np.ndarray,
        watch: tuple[np.ndarray, np.ndarray],
        tune: tuple[np.ndarray, np.ndarray],
    ) -> Ensemble:
        """Learns on one part, stops on a second (`watch`), and finds the level on a third (`tune`), with real outcomes."""
        for m in self.members.values():
            m.fit(x, label, watch)
        return self.level(*tune)

    def level(self, x: np.ndarray, bad: np.ndarray) -> Ensemble:
        s = self.scores(x)
        self.mean, self.sd = s.mean(axis=0), s.std(axis=0)
        self.line = Line().fit(self.team(s), bad)
        self.own = [Line().fit(v, bad) for v in ((s - self.mean) / self.sd).T]
        return self

    def listen(self, x: np.ndarray, bad: np.ndarray) -> list[dict[str, float]]:
        """How much should each forest count? Every mixture in steps of a tenth is tried on people from whom no tree has learnt, and judged by the
        log loss of its calibrated chances in five folds. Mixtures of unlike models are among the best rules in credit scoring (Lessmann and
        others, 2015), and here one can see what that is worth. Returns all tries, so that the choice can be checked."""
        z, tries = (self.scores(x) - self.mean) / self.sd, []
        folds = list(StratifiedKFold(5, shuffle=True, random_state=settings.SEED).split(z, bad))
        for i in range(11):
            for j in range(11 - i):
                voice = np.array([i, j, 10 - i - j]) / 10
                v = z @ voice
                loss = np.mean([log_loss(bad[b], Line().fit(v[a], bad[a])(v[b]), labels=[0, 1]) for a, b in folds])
                tries.append(
                    {
                        **dict(zip(self.members, voice)),
                        "log loss": float(loss),
                        "every forest heard": bool(voice.min() >= LEAST),
                    }
                )
        best = min((t for t in tries if t["every forest heard"]), key=lambda t: t["log loss"])
        self.voice = np.array([best[n] for n in self.members])
        self.level(x, bad)
        return tries

    @property
    def b(self) -> np.ndarray:
        """What one point of each forest's own score adds to the score of the team."""
        return (np.array([VOICES[n] for n in self.members]) if self.voice is None else self.voice) / self.sd

    def scores(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([m.score(x) for m in self.members.values()])

    def team(self, scores: np.ndarray) -> np.ndarray:
        return (scores - self.mean) @ self.b

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.team(self.scores(x))

    def pd(self, x: np.ndarray) -> np.ndarray:
        return self.line(self.score(x))

    def each(self, scores: np.ndarray) -> np.ndarray:
        """people x forests: what each of them would say alone."""
        return np.column_stack([line(v) for line, v in zip(self.own, ((scores - self.mean) / self.sd).T)])


@dataclass
class Scorecard:
    """The rule to beat: a points scorecard as banks have used for decades. Every question is cut into bins, every bin gets its weight of
    evidence (how much more often good customers stand in it than bad ones), and a logistic regression adds them up."""

    bins: int = 8
    edges: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    value: dict = field(default_factory=dict)  # information value of every question
    model: LogisticRegression | None = None

    def _place(self, name: str, v: np.ndarray) -> np.ndarray:
        return np.where(np.isnan(v), len(self.edges[name]) + 1, np.searchsorted(self.edges[name], v, side="right"))

    def fit(self, x: pd.DataFrame, bad: np.ndarray) -> Scorecard:
        goods, bads = (bad == 0).sum(), (bad == 1).sum()
        for name in x:
            v = x[name].to_numpy(float)
            self.edges[name] = np.unique(np.nanquantile(v, np.linspace(0, 1, self.bins + 1)[1:-1]))
            at = self._place(name, v)
            size = len(self.edges[name]) + 2
            g, b = np.bincount(at[bad == 0], minlength=size) + 0.5, np.bincount(at[bad == 1], minlength=size) + 0.5
            self.evidence[name] = np.log((g / goods) / (b / bads))
            self.value[name] = float(((g / goods - b / bads) * self.evidence[name]).sum())
        self.model = LogisticRegression(C=1.0, max_iter=1000).fit(self._words(x), bad)
        return self

    def soften(self, x: pd.DataFrame, t: np.ndarray) -> Scorecard:
        """The same card with softened labels (fair.py).

        Everybody stands in the table twice, once as bad with weight t and once as good with 1 - t."""
        w = self._words(x)
        card = replace(self, model=LogisticRegression(C=1.0, max_iter=1000))
        card.model.fit(np.concatenate([w, w]), np.repeat([1, 0], len(t)), sample_weight=np.concatenate([t, 1 - t]))
        return card

    def _words(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.evidence[n][self._place(n, x[n].to_numpy(float))] for n in self.edges])

    def pd(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._words(x))[:, 1]


def matrix(x: pd.DataFrame) -> np.ndarray:
    return x[ALLOWED].to_numpy(np.float32)
