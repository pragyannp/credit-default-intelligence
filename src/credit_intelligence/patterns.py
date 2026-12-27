"""Rules that a person can say out loud: the logical analysis of data (LAD).

Three forests hold thousands of trees, and nobody can recite them. LAD looks for the opposite: a handful of short sentences such as "the scores
are below 0.4 and the goods cover less than 90% of the loan" that hold for many people in difficulties and for few others. The steps are those of
Boros, Hammer, Ibaraki, Kogan, Mayoraz and Muchnik (2000), in the way in which Kar Gangopadhyay, Sheth and Chauhan use them against fraud (2023):

    1. binarise     every answer is cut at a few points, and each cut becomes a yes-or-no question
    2. support set  of all these questions only the most telling ones stay (mutual information, without near copies)
    3. patterns     all combinations of one, two and three of them, from the bottom up, if enough people are covered
    4. theory       as few patterns as possible that together cover as much as possible (greedy set cover)

One thing had to change. With fraud a pattern can be nearly pure, whereas here two people with the same answers may end differently. Nobody will find
a rule after which nine of ten people default. So a pattern doesn't have to be pure, it has to be worth it: among the people whom it adds, more must
get into difficulties than the threshold of the desk allows (threshold.py). Then a "no" to them is worth more than a "yes".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import ALLOWED, QUESTIONS

CUTS = 9  # ten equal groups of people for each answer
QUESTIONS_KEPT = 48
COPY = 0.85  # two questions that agree more than this are the same question
FEWEST = 0.01  # a pattern covers at least one in a hundred of the people in difficulties
TRIED = 1500  # patterns that take part in the cover, those worth most on their own
NEW = 0.004  # a further pattern must bring at least 4 new people in 1,000
MOST = 12
PURE = (0.17, 0.2, 0.23, 0.26)  # two to three times the usual share of difficulties
SHORTER = (
    1.08  # a longer pattern must be at least 8% riskier than the shorter ones inside it, or the shorter one is used
)


@dataclass(frozen=True)
class Literal:
    """One yes-or-no question: is this answer below the cut, or at least as high?"""

    name: str
    cut: float
    below: bool

    def holds(self, x: np.ndarray) -> np.ndarray:
        v = x[:, ALLOWED.index(self.name)]
        return v < self.cut if self.below else v >= self.cut  # an answer that isn't known never fulfils anything


def literals(x: np.ndarray, bad: np.ndarray) -> list[Literal]:
    """The most telling questions. Where a direction is known (features.py), only the one that makes sense is asked."""
    told = []
    for j, name in enumerate(ALLOWED):
        v = x[:, j]
        for cut in np.unique(np.nanquantile(v, np.linspace(0, 1, CUTS + 2)[1:-1])):
            for below in (True, False):
                if QUESTIONS[name][0] and below != (QUESTIONS[name][0] < 0):
                    continue
                q = Literal(name, float(cut), below)
                on = q.holds(x)
                if 0.01 < on.mean() < 0.99 and bad[on].mean() > bad.mean():
                    told.append((_information(on, bad), q, on))
    told.sort(key=lambda t: -t[0])
    kept: list[tuple[Literal, np.ndarray]] = []
    for _, q, on in told:
        if len(kept) == QUESTIONS_KEPT:
            break
        c = on - on.mean()
        if all(abs((c * (o - o.mean())).mean()) < COPY * on.std() * o.std() for _, o in kept):
            kept.append((q, on))
    return [q for q, _ in kept]


def _information(on: np.ndarray, bad: np.ndarray) -> float:
    """Mutual information between a yes-or-no question and what became of the people."""
    entropy = lambda p: 0.0 if p in (0.0, 1.0) else -(p * np.log(p) + (1 - p) * np.log(1 - p))
    a = on.mean()
    return entropy(bad.mean()) - a * entropy(bad[on].mean()) - (1 - a) * entropy(bad[~on].mean())


def generate(b: np.ndarray, bad: np.ndarray) -> list[tuple[int, ...]]:
    """All patterns up to degree three that cover enough people, and that are clearly riskier than every shorter pattern inside them.

    b holds people x questions. Multiplying it with itself counts all pairs at once, and once more for each question all triples."""
    f, y = b.astype(np.float32), bad.astype(np.float32)
    n = f.shape[1]
    fewest = FEWEST * bad.sum()
    all_2, bad_2 = f.T @ f, (f * y[:, None]).T @ f
    risk_2 = np.where(bad_2 >= fewest, bad_2 / np.maximum(all_2, 1), 0)  # the diagonal holds the single questions
    risk_1 = np.diag(risk_2)
    out = [(i,) for i in range(n) if risk_1[i] > 0]
    for i in range(n):
        out += [(i, j) for j in range(i + 1, n) if risk_2[i, j] > SHORTER * max(risk_1[i], risk_1[j])]
        on = b[:, i]
        g = f[on]
        all_3, bad_3 = g.T @ g, (g * y[on][:, None]).T @ g
        risk_3 = np.where(bad_3 >= fewest, bad_3 / np.maximum(all_3, 1), 0)
        inside = np.maximum(np.maximum(risk_2[i][:, None], risk_2[i][None, :]), risk_2)
        j, k = np.nonzero(np.triu(risk_3 > SHORTER * inside, 1))
        out += [(i, int(u), int(v)) for u, v in zip(j, k) if u > i]
    return out


@dataclass
class Theory:
    """A short list of patterns. Whoever fulfils at least one of them hears a no."""

    threshold: float  # the share of difficulties from which a no is worth it
    pure: float  # LAD's homogeneity: the least share of difficulties inside a pattern
    found: int  # patterns that were there to choose from
    patterns: list[tuple[Literal, ...]] = field(default_factory=list)

    def fires(self, x: np.ndarray) -> np.ndarray:
        """people x patterns"""
        return np.column_stack([_all(p, x) for p in self.patterns]) if self.patterns else np.zeros((len(x), 0), bool)

    def says_no(self, x: np.ndarray) -> np.ndarray:
        return self.fires(x).any(axis=1)

    def words(self) -> list[str]:
        return [", ".join(say(q) for q in p) for p in self.patterns]


def worth(no: np.ndarray, bad: np.ndarray, threshold: float) -> float:
    """What saying no to these people is worth, against a yes for everybody. A no to somebody in difficulties saves, a no to anybody else costs."""
    return float((bad[no] * (1 - threshold) - (1 - bad[no]) * threshold).sum())


def search(x: np.ndarray, bad: np.ndarray, x_check: np.ndarray, bad_check: np.ndarray, threshold: float) -> Theory:
    """One theory for each level of purity, and the one that is worth most to people from whom nothing was learnt."""
    questions = literals(x, bad)
    b = np.column_stack([q.holds(x) for q in questions])
    all_ = generate(b, bad)
    size, ill = np.empty(len(all_)), np.empty(len(all_))
    for i, p in enumerate(all_):
        on = b[:, p[0]] if len(p) == 1 else b[:, list(p)].all(axis=1)
        size[i], ill[i] = on.sum(), bad[on].sum()
    theories = []
    for pure in PURE:
        gain = np.where(ill >= pure * size, ill - threshold * size, 0)
        some = [all_[i] for i in np.argsort(-gain)[:TRIED] if gain[i] > 0]
        theories.append(_cover(some, questions, b, bad, x_check, bad_check, Theory(threshold, pure, len(all_))))
    return max(theories, key=lambda t: worth(t.says_no(x_check), bad_check, threshold))


def _cover(
    some: list,
    questions: list[Literal],
    b: np.ndarray,
    bad: np.ndarray,
    x_check: np.ndarray,
    bad_check: np.ndarray,
    t: Theory,
) -> Theory:
    """Step by step the pattern that adds most to those already chosen. One that doesn't help the people of the check is left out."""
    cover = np.column_stack([b[:, list(p)].all(axis=1) for p in some]) if some else np.zeros((len(b), 0), bool)
    free, check, each = np.ones(len(b), bool), np.zeros(len(x_check), bool), bad - t.threshold
    while some and len(t.patterns) < MOST:
        w, f = (each * free).astype(np.float32), free.astype(np.float32)
        parts = np.array_split(cover, max(1, cover.shape[1] // 250), axis=1)
        adds, new_people = np.concatenate([w @ part for part in parts]), np.concatenate([f @ part for part in parts])
        adds[new_people < NEW * len(b)] = 0
        i = int(adds.argmax())
        if adds[i] <= 0:
            break
        p = tuple(questions[j] for j in some[i])
        new = _all(p, x_check) & ~check
        free &= ~cover[:, i]
        if worth(new, bad_check, t.threshold) > 0:
            t.patterns.append(p)
            check |= new
    return t


def _all(p: tuple[Literal, ...], x: np.ndarray) -> np.ndarray:
    return np.logical_and.reduce([q.holds(x) for q in p])


PLAIN = {  # the answers that come up most, as one would say them
    "score_mean": "mean bureau score {} {:.2f}",
    "score_low": "lowest bureau score {} {:.2f}",
    "score_high": "highest bureau score {} {:.2f}",
    "score_1": "first bureau's score {} {:.2f}",
    "score_2": "second bureau's score {} {:.2f}",
    "score_3": "third bureau's score {} {:.2f}",
    "years_in_job": "time in the job {} {:.1f} years",
    "goods_to_credit": "part of the loan covered by the goods {} {:.0%}",
}


def say(q: Literal) -> str:
    way = "below" if q.below else "at least"
    if q.name in PLAIN:
        return PLAIN[q.name].format(way, q.cut)
    words = QUESTIONS[q.name][1].removeprefix("Your ").removeprefix("The ")
    return f"{words[0].lower()}{words[1:]} {way} {q.cut:,.3g}"
