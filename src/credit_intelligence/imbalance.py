"""One applicant in twelve gets into difficulties. Does the model have to be helped to see them?

    stratify   every part of the data, and every fold, gets the same share of defaults. Always done, costs nothing
    weights    a default counts as many times more as defaults are rarer
    fewer      good customers are left out until both sides are equal
    SMOTE      new defaults are invented on the line between a real one and one of its five nearest neighbours

SMOTE may only ever touch the rows from which a model learns. When it is done before the split, the exam is full of cousins of the rows the
model has seen, and the result looks wonderful. `smote_before_the_split` does exactly that, to show how wonderful.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, fbeta_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import calibration, settings
from .forests import RandomForest, XGBoost, sigmoid


def filled(x: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """SMOTE measures distances, and with a missing answer there is none. So the usual answer steps in."""
    return np.where(np.isnan(x), usual, x).astype(np.float32)


def smote(x: np.ndarray, bad: np.ndarray, share: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """`share` invented and real defaults together for every good customer. Distances are taken on a common scale."""
    usual, scale = np.nanmedian(x, axis=0), np.nanstd(x, axis=0) + 1e-9
    z, y = SMOTE(sampling_strategy=share, k_neighbors=5, random_state=settings.SEED).fit_resample(
        filled(x, usual) / scale, bad
    )
    return (z * scale).astype(np.float32), y


def best_f2(p: np.ndarray, bad: np.ndarray) -> float:
    """The cut with the best F2, in which a missed default weighs four times as much as a false alarm. Chosen on the tuning part."""
    cuts = np.unique(np.quantile(p, np.linspace(0.5, 0.98, 97)))
    return float(cuts[np.argmax([fbeta_score(bad, p >= t, beta=2) for t in cuts])])


def report(p: np.ndarray, bad: np.ndarray, cut: float) -> dict[str, float]:
    return {
        "auc": roc_auc_score(bad, p),
        "pr_auc": average_precision_score(bad, p),
        "f2_half": fbeta_score(bad, p >= 0.5, beta=2),
        "f2_best": fbeta_score(bad, p >= cut, beta=2),
        "cut": cut,
        "mean_pd": float(p.mean()),
        "calibration_error": calibration.error(p, bad),
    }


def compare(x: np.ndarray, bad: np.ndarray, learn: np.ndarray, tune: np.ndarray, exam: np.ndarray) -> pd.DataFrame:
    """The four ways for two of the forests, judged on real customers only."""
    rng, y = np.random.default_rng(settings.SEED), bad.astype(float)
    usual = np.nanmedian(x[learn], axis=0)
    good, bads = learn[bad[learn] == 0], learn[bad[learn] == 1]
    fewer = np.concatenate([rng.choice(good, len(bads), replace=False), bads])
    sx, sy = smote(x[learn], y[learn])
    ways = {
        "Nothing": (x[learn], y[learn], None, x),
        "Weights": (x[learn], y[learn], np.where(bad[learn] == 1, len(good) / len(bads), 1.0), x),
        "Fewer good ones": (x[fewer], y[fewer], None, x),
        "SMOTE": (sx, sy, None, filled(x, usual)),
    }
    rows = []
    for way, (a, b, w, everybody) in ways.items():
        for name, model in (("XGBoost", XGBoost(rounds=500)), ("Random forest", RandomForest(trees=150))):
            model.fit(a, b, weight=w)
            to_pd = sigmoid if name == "XGBoost" else (lambda s: s)
            p_tune, p = to_pd(model.score(everybody[tune])), to_pd(model.score(everybody[exam]))
            rows.append({"model": name, "help": way, **report(p, bad[exam], best_f2(p_tune, bad[tune]))})
    return pd.DataFrame(rows)


def smote_before_the_split(
    x: np.ndarray, bad: np.ndarray, honest_exam: np.ndarray, learn: np.ndarray
) -> dict[str, float]:
    """The trap: invent first, split afterwards. Returns the F2 one would report, and the F2 of the same model on real customers."""
    rows = np.sort(learn)
    sx, sy = smote(x[rows], bad[rows].astype(float))
    a, b, ya, yb = train_test_split(sx, sy, test_size=0.25, stratify=sy, random_state=settings.SEED)
    m = XGBoost(rounds=500).fit(a, ya)
    p, q = sigmoid(m.score(b)), sigmoid(m.score(filled(x[honest_exam], np.nanmedian(x[rows], axis=0))))
    return {
        "reported f2": fbeta_score(yb, p >= 0.5, beta=2),
        "reported auc": roc_auc_score(yb, p),
        "real f2": fbeta_score(bad[honest_exam], q >= 0.5, beta=2),
        "real auc": roc_auc_score(bad[honest_exam], q),
    }
