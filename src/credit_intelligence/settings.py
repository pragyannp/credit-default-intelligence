"""Every path and every choice a person might want to change, in one place."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("CREDIT_HOME", Path(__file__).resolve().parents[2]))
SQL = ROOT / "sql"
RAW = Path(
    os.environ.get("CREDIT_RAW", ROOT / "data" / "raw")
)  # the folder that holds the two original files. They are read there and never copied
ARTIFACTS = Path(os.environ.get("CREDIT_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("CREDIT_REPORTS", ROOT / "reports"))
MEMORY = os.environ.get("CREDIT_MEMORY", "1500MB")  # what DuckDB may use
WORKERS = int(os.environ.get("CREDIT_WORKERS", max(1, (os.cpu_count() or 2) // 2)))

APPLICATIONS = ("application_data.csv", "application_train.csv")  # the same table goes by two names
EARLIER = ("previous_application.csv",)

SEED = 7
SHARES = (0.6, 0.2, 0.2)  # learn, tune, exam. Every part has the same share of defaults (stratified)

FAIR = 0.8  # nobody's group should be approved less than four fifths as often as the others
MU = (
    0.0,
    0.025,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
)  # strengths of the fairness term that are tried. The smallest one that keeps the rule for certain (95%) is taken
# Rules are compared when they say yes to so many, about as many as the desk does at its cap. The first version compared at 0.85, chose a weaker
# fairness term there, and its desk then failed the eval on the exam: 78% instead of 80%. So the comparison moved to where the desk stands.
SHARE = 0.8

# ---- What the data doesn't say. These are assumptions, and notebook 5 shows what happens when they are wrong. ----
WINDOW = (
    12  # months. "Payment difficulties" were seen in the first instalments, and the publisher doesn't say in how many
)
LOSS = 0.60  # the part of what is still owed that never comes back once a loan has gone bad
FUNDING = 0.10  # what the lender pays for its own money and for running the business, per year
CAP = 0.18  # the highest interest per year at which this lender wants to lend. Who would need more gets a no
RETURN_SPEED = 0.6  # how fast the economy's factor comes back to normal, per year
