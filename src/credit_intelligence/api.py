"""The desk as a web service.   python -m credit_intelligence serve   then open http://127.0.0.1:8000/docs

POST /decide   an application, any answer may be missing  ->  the verdict, the PD, both clocks, the fair rate, and the reasons
GET  /policy   which answers are used, which are forbidden, and which limits hold
GET  /health   is the service awake?

Every answer carries a record of how it came about (the version, a fingerprint of the model and of the input), so that a decision can be explained
years later. Nothing about the person is stored here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, features, pipeline, settings, value
from .desk import NO, Desk

log = logging.getLogger("credit_intelligence.api")
FORBIDDEN = {
    "gender",
    "sex",
    "age",
    "birth_date",
    "race",
    "colour",
    "color",
    "religion",
    "nationality",
    "family",
    "family_status",
    "marital_status",
    "children",
    "pregnant",
}


class Application(BaseModel):
    """What somebody asks for. Answers can be left out, and a question that isn't on the list is refused."""

    model_config = ConfigDict(extra="forbid")
    credit: Annotated[float, Field(ge=10_000, le=5_000_000, examples=[540_000])]
    instalment: Annotated[float, Field(ge=500, le=300_000, examples=[27_000], description="per month")]
    income: Annotated[
        float, Field(ge=10_000, le=5_000_000, examples=[160_000], description="per month, in the same currency")
    ]
    goods_price: Annotated[float | None, Field(ge=0, le=5_000_000)] = None
    score_1: Annotated[
        float | None, Field(ge=0, le=1, description="scores of three credit bureaus, 0 to 1, higher is better")
    ] = None
    score_2: Annotated[float | None, Field(ge=0, le=1, examples=[0.55])] = None
    score_3: Annotated[float | None, Field(ge=0, le=1, examples=[0.5])] = None
    years_in_job: Annotated[float | None, Field(ge=0, le=60, examples=[4])] = None
    other: dict[str, float] = Field(default_factory=dict, description="any other answer that GET /policy lists")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.desk = pipeline.load()
    app.state.fingerprint = hashlib.sha256((settings.ARTIFACTS / "desk.pkl").read_bytes()).hexdigest()[:16]
    yield


app = FastAPI(
    title="Credit default intelligence",
    version=__version__,
    lifespan=lifespan,
    description="Who will default, when, and why the model thinks so",
)


@app.middleware("http")
async def write_down(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    log.info(
        "%s %s -> %s in %.0f ms",
        request.method,
        request.url.path,
        response.status_code,
        1000 * (time.perf_counter() - started),
    )
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/policy")
def policy(request: Request) -> dict:
    return {
        "answers used": {
            n: {"words": w, "direction": {1: "may only raise the risk", -1: "may only lower the risk", 0: "free"}[d]}
            for n, (d, w) in features.QUESTIONS.items()
        },
        "never asked": sorted(FORBIDDEN),
        "cap on the interest per year": request.app.state.desk.cap,
        "four fifths rule": settings.FAIR,
    }


def row(a: Application) -> pd.DataFrame:
    """The application in the words of the model. Whatever isn't known stays unknown."""
    if named := FORBIDDEN & {k.lower() for k in a.other}:
        raise HTTPException(422, f"This desk doesn't want to know {', '.join(sorted(named))}.")
    if unknown := set(a.other) - set(features.ALLOWED):
        raise HTTPException(422, f"There is no question called {sorted(unknown)}. GET /policy lists them.")
    v = dict.fromkeys(features.ALLOWED, np.nan)
    v |= {n: x for n, x in a.model_dump(exclude={"other"}).items() if x is not None}
    v |= {
        "credit_to_instalment": a.credit / a.instalment,
        "credit_to_income": a.credit / a.income,
        "instalment_to_income": a.instalment / a.income,
    }
    scores = [s for s in (a.score_1, a.score_2, a.score_3) if s is not None]
    if scores:
        v |= {"score_mean": float(np.mean(scores)), "score_low": min(scores), "score_high": max(scores)}
    if a.goods_price is not None:
        v["goods_to_credit"] = a.goods_price / a.credit
    v["burden"] = (a.instalment + a.other.get("instalments_running", 0.0)) / a.income
    v["revolving"] = 0.0
    return pd.DataFrame([v | a.other])


@app.post("/decide")
def decide(a: Application, request: Request) -> dict:
    desk: Desk = request.app.state.desk
    frame = row(a)
    if a.credit / a.instalment < 3.5 or a.credit / a.instalment > 60:
        raise HTTPException(422, "The desk knows loans that are paid back in 4 to 60 instalments.")
    d = desk.decide(frame, prices=True).iloc[0]
    loans = desk.loans(frame)
    q, e = value.survival(np.array([d["pd"]]), int(d["months"]), desk.weather)[0], desk.early.hazard(loans)[0]
    reasons = desk.write(frame)[0]
    return {
        "verdict": d["verdict"],
        "chance of payment difficulties": round(float(d["pd"]), 4),
        "highest chance this loan can carry": round(float(d["limit"]), 4),
        "each forest": {n: round(float(d[n]), 4) for n in desk.ensemble.members},
        "fair rate per year": round(float(d["fair_rate"]), 4),
        "rate asked for per year": round(float(d["rate"]), 4),
        "clocks": {
            "months planned": int(d["months"]),
            "still paying as planned, after 12 months": round(float(q[min(12, len(q) - 1)] * np.prod(1 - e[:12])), 4),
            "months the loan will probably last": round(float(d["expected_months"]), 1),
        },
        "reasons": [{"reason": w, "weight": round(s, 3)} for w, s in reasons] if d["verdict"] == NO else [],
        "what counted against": [w for w, _ in reasons],
        "record": {
            "version": __version__,
            "model": request.app.state.fingerprint,
            "input": hashlib.sha256(json.dumps(a.model_dump(), sort_keys=True).encode()).hexdigest()[:16],
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
