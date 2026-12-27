"""An idea from competitions that sounded good and didn't help here. python scripts/ask_the_neighbours.py (about three minutes)

How did the 500 most similar customers pay? Similar in the three bureau scores and in the length of the loan. Their share of difficulties
becomes one more answer for XGBoost. It is judged on the tuning part, never on the exam, and the result goes to reports/ideas.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KDTree

from credit_intelligence import features, forests, pipeline, settings

NEAR = ["score_1", "score_2", "score_3", "credit_to_instalment"]  # what makes two customers similar


def neighbours(p: pipeline.Parts) -> np.ndarray:
    """For the learning part without the person's own fold, so that nobody is their own neighbour."""
    z = p.x[:, [features.ALLOWED.index(n) for n in NEAR]].astype(float)
    z = np.where(np.isnan(z), np.nanmedian(z[p.learn], axis=0), z) / np.nanstd(z[p.learn], axis=0)
    share = np.full(len(z), np.nan)

    def fill(known: np.ndarray, asked: np.ndarray) -> None:
        tree = KDTree(z[known])
        for some in np.array_split(asked, 40):
            share[some] = p.bad[known][tree.query(z[some], 500, return_distance=False)].mean(axis=1)

    for a, b in StratifiedKFold(5, shuffle=True, random_state=2).split(p.learn, p.bad[p.learn]):
        fill(p.learn[a], p.learn[b])
    fill(p.learn, np.concatenate([p.watch, p.tune]))
    return share


def boosted(x: np.ndarray, p: pipeline.Parts, seed: int) -> np.ndarray:
    part = lambda rows: xgb.DMatrix(x[rows], p.bad[rows])
    options = {
        **forests.XGBoost().options,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
    }
    options |= {"nthread": settings.WORKERS, "seed": seed}
    m = xgb.train(
        options, part(p.learn), 1500, [(part(p.watch), "watch")], early_stopping_rounds=60, verbose_eval=False
    )
    return m.predict(part(p.tune), iteration_range=(0, m.best_iteration + 1))


def main() -> None:
    p = pipeline.Parts()
    share, bad, rows = neighbours(p), p.bad[p.tune], []
    more = np.column_stack([p.x, share]).astype(np.float32)
    for seed in (1, 2):
        for how, x in (("without", p.x), ("with", more)):
            q = boosted(x, p, seed)
            rows.append(
                {
                    "idea": "neighbours",
                    "model": how,
                    "seed": seed,
                    "auc": roc_auc_score(bad, q),
                    "log_loss": log_loss(bad, q),
                }
            )
    print(pipeline.table(pd.DataFrame(rows), "ideas").to_string(index=False))


if __name__ == "__main__":
    main()
