"""An invented lender with 6,000 applicants, in the same two files and columns as the original. The risk of everybody is known, so that a test can ask
whether the model has found it. Nothing here comes from the original data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PEOPLE = 6000


def write(folder: Path, seed: int = 3) -> pd.DataFrame:
    rng, n = np.random.default_rng(seed), PEOPLE
    folder.mkdir(parents=True, exist_ok=True)
    age = rng.uniform(21, 68, n)
    woman = rng.random(n) < 0.6
    # the scores know the age a little, as they do in the original
    good = rng.normal(0, 1, n) + (age - 44) / 25
    score = lambda noise: np.clip(1 / (1 + np.exp(-(good + rng.normal(0, noise, n)))), 0.01, 0.99)
    s1, s2, s3 = score(0.9), score(0.7), score(0.8)
    credit = np.round(rng.lognormal(13, 0.6, n) / 4500) * 4500 + 45_000
    months = rng.choice([12, 18, 24, 36, 48, 60], n)
    rate = rng.uniform(0.02, 0.045, n)
    instalment = credit * rate / (1 - (1 + rate) ** -months)
    refused = rng.poisson(0.7, n)
    z = -2.75 - 0.9 * good + 0.35 * refused + 0.25 * ~woman
    bad = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    ids = 100_002 + np.arange(n)
    no_job = age > 62
    people = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "TARGET": bad,
            "NAME_CONTRACT_TYPE": np.where(rng.random(n) < 0.1, "Revolving loans", "Cash loans"),
            "CODE_GENDER": np.where(woman, "F", "M"),
            "FLAG_OWN_CAR": np.where(rng.random(n) < 0.35, "Y", "N"),
            "FLAG_OWN_REALTY": np.where(rng.random(n) < 0.7, "Y", "N"),
            "CNT_CHILDREN": rng.poisson(0.4, n),
            "AMT_INCOME_TOTAL": np.round(rng.lognormal(11.9, 0.45, n), -2),
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": instalment.round(1),
            "AMT_GOODS_PRICE": credit * rng.uniform(0.8, 1, n),
            "NAME_INCOME_TYPE": np.where(no_job, "Pensioner", rng.choice(["Working", "State servant"], n)),
            "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary / secondary special"], n),
            "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Widow"], n, p=[0.6, 0.3, 0.1]),
            "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents"], n),
            "REGION_POPULATION_RELATIVE": rng.uniform(0, 0.07, n),
            "DAYS_BIRTH": -(age * 365.25).astype(int),
            "DAYS_EMPLOYED": np.where(no_job, 365243, -(rng.exponential(6, n) * 365).astype(int)),
            "DAYS_REGISTRATION": -(rng.exponential(12, n) * 365).round(),
            "DAYS_ID_PUBLISH": -(rng.uniform(0, 14, n) * 365).astype(int),
            "OWN_CAR_AGE": np.where(rng.random(n) < 0.35, rng.integers(0, 30, n), np.nan),
            "FLAG_WORK_PHONE": rng.integers(0, 2, n),
            "OCCUPATION_TYPE": rng.choice(["Laborers", "Managers", ""], n),
            "REGION_RATING_CLIENT_W_CITY": rng.integers(1, 4, n),
            "REG_CITY_NOT_LIVE_CITY": rng.integers(0, 2, n),
            "REG_CITY_NOT_WORK_CITY": rng.integers(0, 2, n),
            "ORGANIZATION_TYPE": rng.choice(["School", "XNA"], n),
            "EXT_SOURCE_1": np.where(rng.random(n) < 0.5, np.nan, s1),
            "EXT_SOURCE_2": s2,
            "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, s3),
            "OBS_30_CNT_SOCIAL_CIRCLE": rng.poisson(1.4, n),
            "DEF_30_CNT_SOCIAL_CIRCLE": rng.poisson(0.1, n),
            "DAYS_LAST_PHONE_CHANGE": -(rng.exponential(2.5, n) * 365).round(),
            "FLAG_DOCUMENT_3": rng.integers(0, 2, n),
            "AMT_REQ_CREDIT_BUREAU_MON": rng.poisson(0.3, n),
            "AMT_REQ_CREDIT_BUREAU_QRT": rng.poisson(0.3, n),
            "AMT_REQ_CREDIT_BUREAU_YEAR": rng.poisson(1.9, n),
        }
    )
    people.to_csv(folder / "application_data.csv", index=False)
    # earlier applications: refusals as planted, and loans that end early with a chance of 4% a month
    who = np.concatenate([np.repeat(ids, refused), np.repeat(ids, 2)])
    m = len(who)
    no = np.arange(m) < refused.sum()
    plan = rng.choice([6, 12, 24], m)
    r = rng.choice([0.015, 0.025, 0.035, 0.05], m)
    amount = np.round(rng.lognormal(11.5, 0.5, m), -1)
    begun = -rng.integers(400, 2600, m)
    lived = np.minimum(rng.geometric(0.04, m), plan)
    today = -begun // 30 + 1
    running = lived > today
    kind = np.where(rng.random(m) < 0.4, "Cash loans", "Consumer loans")
    given = lambda v: np.where(no, np.nan, v)
    pd.DataFrame(
        {
            "SK_ID_PREV": 1_000_001 + np.arange(m),
            "SK_ID_CURR": who,
            "NAME_CONTRACT_TYPE": kind,
            "AMT_ANNUITY": given(amount * r / (1 - (1 + r) ** -plan)),
            "AMT_APPLICATION": amount,
            "AMT_CREDIT": amount,
            "RATE_DOWN_PAYMENT": given(rng.uniform(0, 0.2, m)),
            "NAME_CONTRACT_STATUS": np.where(no, "Refused", "Approved"),
            "DAYS_DECISION": begun - 20,
            "CODE_REJECT_REASON": np.where(no, rng.choice(["HC", "SCO", "LIMIT"], m), "XAP"),
            "NAME_CLIENT_TYPE": rng.choice(["New", "Repeater"], m),
            "CHANNEL_TYPE": rng.choice(["Credit and cash offices", "Stone"], m),
            "CNT_PAYMENT": given(plan),
            "NAME_YIELD_GROUP": np.where(
                no, "XNA", np.select([r < 0.02, r < 0.03, r < 0.04], ["low_action", "low_normal", "middle"], "high")
            ),
            "DAYS_FIRST_DUE": given(begun),
            "DAYS_LAST_DUE_1ST_VERSION": given(begun + 30 * (plan - 1)),
            "DAYS_LAST_DUE": given(np.where(running, 365243, begun + 30 * (lived - 1))),
            "DAYS_TERMINATION": given(np.where(running, 365243, begun + 30 * (lived - 1) + 5)),
            "NFLAG_INSURED_ON_APPROVAL": given(rng.integers(0, 2, m)),
        }
    ).to_csv(folder / "previous_application.csv", index=False)
    return people.assign(risk=1 / (1 + np.exp(-z)))
