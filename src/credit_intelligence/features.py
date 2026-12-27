"""What the model may look at, in which direction every answer may count, and what the letter to a refused customer calls it.

p_...   protected by law: gender, age, family. Never an input, only used to test and to train fairly
q_...   says who somebody is and not what they do: job, schooling, address, friends. Notebook 3 measures what leaving them out costs
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# name: (direction, words for the letter). +1 means that more of it may only raise the risk, -1 only lower it, 0 lets the data decide.
# A direction keeps reasons honest: nobody is told that a better score has harmed them.
QUESTIONS: dict[str, tuple[int, str]] = {
    "score_mean": (-1, "Your scores at the credit bureaus, taken together"),
    "score_low": (-1, "The lowest of your credit bureau scores"),
    "score_high": (-1, "The highest of your credit bureau scores"),
    "score_1": (-1, "Your score at the first credit bureau"),
    "score_2": (-1, "Your score at the second credit bureau"),
    "score_3": (-1, "Your score at the third credit bureau"),
    "enquiries_year": (1, "The number of credit enquiries in the last year"),
    "enquiries_quarter": (0, "The number of credit enquiries in the last quarter"),
    "enquiries_month": (0, "The number of credit enquiries in the last month"),
    "credit": (0, "The amount of the loan"),
    "instalment": (0, "The size of the monthly instalment"),
    "goods_price": (0, "The price of what the loan is for"),
    "goods_to_credit": (0, "How much of the loan is not covered by the goods"),
    "credit_to_instalment": (0, "How long the loan runs"),
    "revolving": (0, "The kind of credit"),
    "document_3": (0, "The documents handed in with the application"),
    "income": (0, "Your income"),
    "credit_to_income": (0, "The size of the loan compared with your income"),
    "instalment_to_income": (1, "The instalment compared with your income"),
    "burden": (1, "All your instalments together compared with your income"),
    "years_in_job": (-1, "The time in your present job"),
    "years_same_phone": (-1, "The time since your phone number changed"),
    "years_same_id": (-1, "The time since your identity document was renewed"),
    "years_registered": (-1, "The time since your registration changed"),
    "owns_home": (-1, "Whether you own a home"),
    "owns_car": (-1, "Whether you own a car"),
    "car_age": (0, "The age of your car"),
    "works_elsewhere": (0, "The distance between your address and your work"),
    "lives_elsewhere": (0, "The difference between your registered and your present address"),
    "earlier_applications": (0, "The number of earlier applications with us"),
    "earlier_approved": (0, "The number of earlier loans with us"),
    "earlier_refused": (1, "The number of earlier refusals"),
    "refused_share": (1, "The share of your earlier applications that were refused"),
    "refused_last_year": (1, "Refusals within the last year"),
    "refused_for_score": (1, "Earlier refusals because of a score"),
    "refused_for_limit": (1, "Earlier refusals because a limit was reached"),
    "last_was_refused": (1, "The refusal of your latest application"),
    "earlier_cancelled": (0, "The number of applications you withdrew"),
    "years_since_last": (0, "The time since your last application"),
    "years_known": (-1, "How long you have been a customer"),
    "granted_to_asked": (0, "The amounts granted compared with the amounts asked for"),
    "down_payment": (-1, "The down payments on your earlier loans"),
    "usual_term": (0, "The length of your earlier loans"),
    "insured_share": (0, "The insurance on your earlier loans"),
    "dear_share": (1, "The share of expensive loans among your earlier ones"),
    "consumer_loans": (0, "The number of your loans for goods"),
    "cash_loans": (0, "The number of your cash loans"),
    "cards": (0, "The number of your credit lines"),
    "loans_running": (0, "The number of loans that are still running"),
    "instalments_running": (0, "The instalments of loans that are still running"),
    "months_left": (0, "How long your present loans still run"),
    "closed_early": (0, "How often you closed a loan before its time"),
    "days_to_close": (0, "How long it took to close your earlier loans"),
    "months_paid": (0, "The number of months you have paid for earlier loans"),
    "last_price_level": (1, "The price of your last loan"),
    "credit_to_largest": (0, "The size of the loan compared with your largest one before"),
    "instalment_to_usual": (0, "The instalment compared with the ones you are used to"),
    "asked_to_income": (0, "What you asked for within the last year, compared with your income"),
}
ALLOWED = list(QUESTIONS)
DIRECTIONS = [d for d, _ in QUESTIONS.values()]

# In a letter, answers that say the same thing count together. A reason such as "score_low" next to "score_mean" would be one reason twice.
TOPICS: dict[str, list[str]] = {
    "Your credit bureau scores": ["score_mean", "score_low", "score_high", "score_1", "score_2", "score_3"],
    "Recent enquiries about your credit": ["enquiries_year", "enquiries_quarter", "enquiries_month"],
    "The size and the length of the loan": [
        "credit",
        "instalment",
        "credit_to_instalment",
        "revolving",
        "credit_to_largest",
        "instalment_to_usual",
    ],
    "How little of the loan is covered by the goods": ["goods_price", "goods_to_credit", "document_3"],
    "The instalments compared with your income": [
        "income",
        "credit_to_income",
        "instalment_to_income",
        "burden",
        "instalments_running",
        "asked_to_income",
    ],
    "The short time in your present job": ["years_in_job"],
    "Recent changes of phone, papers or address": [
        "years_same_phone",
        "years_same_id",
        "years_registered",
        "works_elsewhere",
        "lives_elsewhere",
    ],
    "What you own": ["owns_home", "owns_car", "car_age"],
    "Earlier refusals": [
        "earlier_refused",
        "refused_share",
        "refused_last_year",
        "refused_for_score",
        "refused_for_limit",
        "last_was_refused",
    ],
    "The short history with us": [
        "years_known",
        "years_since_last",
        "earlier_applications",
        "earlier_approved",
        "earlier_cancelled",
    ],
    "The kind of loans you had before": [
        "dear_share",
        "down_payment",
        "usual_term",
        "insured_share",
        "granted_to_asked",
        "consumer_loans",
        "cash_loans",
        "cards",
        "last_price_level",
    ],
    "How your present and earlier loans are going": [
        "loans_running",
        "months_left",
        "closed_early",
        "days_to_close",
        "months_paid",
    ],
}


def allowed(customers: pd.DataFrame) -> pd.DataFrame:
    """Only what the model may see, always in the same order."""
    return customers[ALLOWED].astype("float32")


def move(x: np.ndarray, **answers: float) -> np.ndarray:
    """The same people with other answers, and with everything that hangs on them. Whoever asks "what if the loan were longer?" also has to
    change the instalment and its share of the income, or the model is asked about people who can't exist.

    scores: all known bureau scores at once. length: credit over instalment. goods: price of the goods over the credit. Or any answer by its name."""
    x, at = x.copy(), {n: i for i, n in enumerate(ALLOWED)}
    for name, value in answers.items():
        if name == "scores":
            known = [at[n] for n in ("score_1", "score_2", "score_3")]
            x[:, known] = np.where(np.isnan(x[:, known]), np.nan, value)
            x[:, [at[n] for n in ("score_mean", "score_low", "score_high")]] = value
        elif name == "length":
            new = x[:, at["credit"]] / value
            grows = new / x[:, at["instalment"]]
            x[:, at["burden"]] += (new - x[:, at["instalment"]]) / x[:, at["income"]]
            for n in ("instalment", "instalment_to_income", "instalment_to_usual"):
                x[:, at[n]] *= grows
            x[:, at["credit_to_instalment"]] = value
        elif name == "goods":
            x[:, at["goods_to_credit"]] = value
            x[:, at["goods_price"]] = value * x[:, at["credit"]]
        else:
            x[:, at[name]] = value
    return x


def protected(customers: pd.DataFrame) -> pd.DataFrame:
    """The groups for the tests. A gender that isn't given stays out of the comparison."""
    age = customers["p_age"]
    return pd.DataFrame(
        {
            "gender": customers["p_gender"].map({"F": "Women", "M": "Men"}),
            "age": pd.cut(
                age, [0, 30, 45, 62, 200], right=False, labels=["Under 30", "30 to 44", "45 to 61", "62 and over"]
            ).astype(str),
            "family": customers["p_family"].map(
                {
                    "Married": "Married",
                    "Civil marriage": "Living together",
                    "Single / not married": "Single",
                    "Separated": "Separated",
                    "Widow": "Widowed",
                }
            ),
        },
        index=customers.index,
    )
