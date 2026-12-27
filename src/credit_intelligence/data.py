"""Reads the two original files where they are. DuckDB works through 570 MB of text in a few seconds, so nothing has to be copied."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import settings


def original(names: tuple[str, ...]) -> str:
    """Where one of the two original files is."""
    for name in names:
        if (settings.RAW / name).exists():
            return (settings.RAW / name).as_posix()
    raise FileNotFoundError(
        f"{' or '.join(names)} not found in {settings.RAW}. data/README.md says where it comes from, and CREDIT_RAW can name another folder."
    )


def connect() -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(config={"memory_limit": settings.MEMORY, "threads": settings.WORKERS})
    settings.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    db.execute("set temp_directory = ?", [str(settings.ARTIFACTS / "duckdb")])
    db.execute("set variable applications = ?", [original(settings.APPLICATIONS)])
    db.execute("set variable earlier = ?", [original(settings.EARLIER)])
    db.execute((settings.SQL / "00_open.sql").read_text(encoding="utf-8"))
    return db


def ask(name: str) -> pd.DataFrame:
    """The answer to one of the questions in sql/."""
    with connect() as db:
        return db.sql((settings.SQL / f"{name}.sql").read_text(encoding="utf-8")).df()


def customers() -> pd.DataFrame:
    """One row for every applicant. Numbers are rounded to 32 bits, so that two runs on several threads give the same table."""
    frame = ask("02_customers")
    numbers = frame.select_dtypes("number").columns.difference(["id", "bad"])
    frame[numbers] = frame[numbers].astype(np.float32)
    frame["bad"] = frame["bad"].astype(np.int8)
    return frame


def loan_lives() -> pd.DataFrame:
    frame = ask("03_loan_lives")
    numbers = frame.select_dtypes("number").columns.difference(["loan", "id"])
    frame[numbers] = frame[numbers].astype(np.float32)
    return frame


def split(bad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows to learn from, to tune on, and for the exam. Stratified: each part has the same share of defaults."""
    rows = np.arange(len(bad))
    learn, rest = train_test_split(rows, train_size=settings.SHARES[0], stratify=bad, random_state=settings.SEED)
    tune, exam = train_test_split(
        rest,
        train_size=settings.SHARES[1] / (settings.SHARES[1] + settings.SHARES[2]),
        stratify=bad[rest],
        random_state=settings.SEED,
    )
    return np.sort(learn), np.sort(tune), np.sort(exam)
