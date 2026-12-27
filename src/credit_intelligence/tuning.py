"""How the hyperparameters of the three forests were found: random search with successive halving and stratified cross-validation.

    1  draw many settings at random from the ranges below (the ones used by hand before are always the first candidate)
    2  try all of them on a small part of the learning data, in three stratified folds
    3  keep the best third, give them more data, and repeat until the last few have seen everything

The exam and the tuning part are never touched. The judge is the log loss and not the AUC, because the hazard process needs a true
probability and not only a good order. Every boosted model stops early on a slice of its own training fold, so that the fold that judges
hasn't helped to choose the number of trees. All trials are kept in reports/tuning.csv, and the winners in reports/options.json.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import settings
from .forests import BY_HAND, CatBoost, RandomForest, XGBoost, sigmoid

log = logging.getLogger(__name__)

SPACE = {
    "Random forest": {
        "min_samples_leaf": randint(10, 120),
        "max_features": uniform(0.08, 0.42),
        "max_samples": uniform(0.4, 0.5),
        "max_leaf_nodes": randint(400, 1200),
    },
    "XGBoost": {
        "eta": loguniform(0.02, 0.1),
        "max_depth": randint(3, 8),
        "min_child_weight": loguniform(5, 200),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.2, 0.6),
        "reg_lambda": loguniform(0.5, 50),
        "reg_alpha": loguniform(0.001, 10),
    },
    "CatBoost": {
        "learning_rate": loguniform(0.03, 0.12),
        "depth": randint(4, 8),
        "l2_leaf_reg": loguniform(1, 50),
        "rsm": uniform(0.2, 0.6),
        "random_strength": loguniform(0.3, 5),
    },
}
TRIALS = {"Random forest": 12, "XGBoost": 27, "CatBoost": 18}
ROWS = (30_000, 80_000, None)  # how much data each round of the halving gets
FOLDS = 3
MODELS = {"Random forest": RandomForest, "XGBoost": XGBoost, "CatBoost": CatBoost}


def draw(name: str, n: int, rng: np.random.Generator) -> list[dict]:
    """The settings used by hand first, then n - 1 drawn at random."""
    plain = lambda v: int(v) if isinstance(v, (int, np.integer)) else round(float(v), 5)
    return [dict(BY_HAND[name])] + [
        {k: plain(d.rvs(random_state=rng)) for k, d in SPACE[name].items()} for _ in range(n - 1)
    ]


def cross_validate(name: str, options: dict, x: np.ndarray, bad: np.ndarray) -> dict[str, float]:
    """Three stratified folds. Every fold is judged by a model that has never seen it."""
    losses, aucs, trees = [], [], []
    for train, judge in StratifiedKFold(FOLDS, shuffle=True, random_state=settings.SEED).split(x, bad):
        model = MODELS[name](options=options)
        if name == "Random forest":
            p = model.fit(x[train], bad[train].astype(float)).score(x[judge])
            trees.append(model.trees)
        else:
            grow, stop = train_test_split(train, test_size=0.12, stratify=bad[train], random_state=settings.SEED)
            p = sigmoid(model.fit(x[grow], bad[grow].astype(float), (x[stop], bad[stop].astype(float))).score(x[judge]))
            trees.append(model.size())
        losses.append(log_loss(bad[judge], np.clip(p, 1e-6, 1 - 1e-6)))
        aucs.append(roc_auc_score(bad[judge], p))
    return {
        "log_loss": float(np.mean(losses)),
        "log_loss_sd": float(np.std(losses)),
        "auc": float(np.mean(aucs)),
        "auc_sd": float(np.std(aucs)),
        "trees": float(np.mean(trees)),
    }


def halving(name: str, x: np.ndarray, bad: np.ndarray, trials: int | None = None, rows: tuple = ROWS) -> pd.DataFrame:
    """All trials of one forest, round by round."""
    rng = np.random.default_rng(settings.SEED)
    alive = list(enumerate(draw(name, trials or TRIALS[name], rng)))
    done = []
    for round_, size in enumerate(rows, 1):
        some = (
            np.arange(len(x))
            if size is None or size >= len(x)
            else train_test_split(np.arange(len(x)), train_size=size, stratify=bad, random_state=settings.SEED)[0]
        )
        results = []
        for number, options in alive:
            started = time.perf_counter()
            r = cross_validate(name, options, x[some], bad[some])
            results.append((r["log_loss"], number, options))
            done.append(
                {
                    "forest": name,
                    "round": round_,
                    "rows": len(some),
                    "trial": number,
                    "by hand": number == 0,
                    **r,
                    "seconds": round(time.perf_counter() - started, 1),
                    "options": json.dumps(options),
                }
            )
        results.sort(key=lambda t: t[0])
        keep = max(2, int(np.ceil(len(results) / 3)))
        alive = [
            (n, o) for place, (_, n, o) in enumerate(results) if place < keep or n == 0
        ]  # the settings by hand stay, to compare with
        log.info(
            "%s, round %d: %d settings on %d people, best log loss %.5f",
            name,
            round_,
            len(results),
            len(some),
            results[0][0],
        )
    return pd.DataFrame(done)


def best(trials: pd.DataFrame) -> dict[str, dict]:
    """The winner of the last round of every forest."""
    last = trials[trials["round"] == trials.groupby("forest")["round"].transform("max")]
    return {f: json.loads(t.sort_values("log_loss")["options"].iloc[0]) for f, t in last.groupby("forest")}
