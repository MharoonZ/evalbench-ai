"""Deterministic generator for the original synthetic churn dataset.

The data is **entirely synthetic**: every row is drawn from the distributions below with a fixed seed. It
describes no real customer and is not derived from any third-party dataset. It exists to exercise
categorical encoding and missing-value imputation, which none of the scikit-learn toy datasets do.

``benchmarks/ml/generate_synthetic_churn.py`` writes the output of :func:`generate_synthetic_churn` to
``benchmarks/ml/synthetic_churn.csv``; a unit test asserts the checked-in file matches the generator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SYNTHETIC_CHURN_SEED = 20240607
SYNTHETIC_CHURN_ROWS = 600
SYNTHETIC_CHURN_TARGET = "churned"


def generate_synthetic_churn(
    n_rows: int = SYNTHETIC_CHURN_ROWS, seed: int = SYNTHETIC_CHURN_SEED
) -> pd.DataFrame:
    """Return the synthetic churn table (mixed numeric/categorical features, about 4% missing cells).

    The label follows a known logistic model of the *complete* features, so a reasonable classifier
    reaches roughly 0.75-0.8 accuracy while the Bayes error stays clearly above zero. Missingness is injected
    after the label is drawn (missing completely at random), so imputation is needed but not informative.
    """
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "standard", "premium"], size=n_rows, p=[0.45, 0.35, 0.20])
    region = rng.choice(["north", "south", "east", "west"], size=n_rows)
    contract = rng.choice(["monthly", "annual"], size=n_rows, p=[0.6, 0.4])
    payment = rng.choice(["card", "invoice", "wallet"], size=n_rows, p=[0.5, 0.3, 0.2])
    tenure = rng.integers(1, 73, size=n_rows)
    age = np.clip(rng.normal(41, 12, size=n_rows), 18, 80).round(0)
    base_price = np.select([plan == "basic", plan == "standard"], [19.0, 39.0], default=79.0)
    monthly_spend = (base_price + rng.normal(0, 6, size=n_rows)).round(2)
    support_tickets = rng.poisson(1.4, size=n_rows)
    logins = np.clip(rng.normal(14, 6, size=n_rows), 0, None).round(0)

    logit = (
        -0.4
        + 1.1 * (contract == "monthly")
        - 0.045 * tenure
        + 0.55 * support_tickets
        - 0.08 * logins
        + 0.6 * (plan == "basic")
        - 0.5 * (plan == "premium")
        + 0.4 * (payment == "invoice")
        + 0.25 * (region == "north")
    )
    churned = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    frame = pd.DataFrame(
        {
            "tenure_months": tenure.astype(float),
            "age": age,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets.astype(float),
            "logins_per_month": logins,
            "plan": plan,
            "region": region,
            "contract": contract,
            "payment_method": payment,
            SYNTHETIC_CHURN_TARGET: np.where(churned == 1, "yes", "no"),
        }
    )
    for column, rate in (
        ("age", 0.08),
        ("monthly_spend", 0.06),
        ("logins_per_month", 0.10),
        ("region", 0.07),
        ("payment_method", 0.05),
    ):
        mask = rng.random(n_rows) < rate
        frame.loc[mask, column] = np.nan
    return frame


def synthetic_churn_csv(n_rows: int = SYNTHETIC_CHURN_ROWS, seed: int = SYNTHETIC_CHURN_SEED) -> str:
    """CSV text of the dataset with a fixed float format so the file is byte-stable."""
    return generate_synthetic_churn(n_rows, seed).to_csv(
        index=False, float_format="%.2f", lineterminator="\n"
    )
