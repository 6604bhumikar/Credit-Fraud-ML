from __future__ import annotations

import numpy as np
import pandas as pd


CREDIT_FEATURES = [
    "annual_income",
    "loan_amount",
    "debt_to_income",
    "credit_history_months",
    "delinquencies_2y",
    "open_accounts",
    "employment_years",
    "interest_rate",
    "home_ownership",
    "purpose",
]

FRAUD_FEATURES = [
    "transaction_amount",
    "account_age_days",
    "merchant_risk_score",
    "velocity_1h",
    "distance_from_home_km",
    "device_trust_score",
    "hour",
    "is_foreign",
    "channel",
    "merchant_category",
]


def make_credit_data(n_samples: int = 3200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    income = rng.lognormal(mean=10.85, sigma=0.45, size=n_samples).clip(18000, 240000)
    loan_amount = rng.lognormal(mean=9.8, sigma=0.55, size=n_samples).clip(1000, 90000)
    debt_to_income = rng.beta(2.1, 5.8, size=n_samples).clip(0.02, 0.92)
    history = rng.gamma(shape=5.5, scale=18, size=n_samples).clip(1, 360)
    delinquencies = rng.poisson(lam=0.35 + 0.9 * (debt_to_income > 0.45), size=n_samples).clip(0, 8)
    open_accounts = rng.poisson(lam=6.5, size=n_samples).clip(1, 28)
    employment = rng.gamma(shape=2.1, scale=2.2, size=n_samples).clip(0, 35)
    interest_rate = (
        rng.normal(10.5, 3.1, size=n_samples)
        + 7.5 * debt_to_income
        + 0.35 * delinquencies
        - 0.01 * history
    ).clip(4.5, 34)
    home = rng.choice(["rent", "mortgage", "own"], size=n_samples, p=[0.43, 0.43, 0.14])
    purpose = rng.choice(
        ["debt_consolidation", "small_business", "medical", "education", "home_improvement"],
        size=n_samples,
        p=[0.42, 0.16, 0.13, 0.14, 0.15],
    )

    logit = (
        -3.25
        + 3.4 * debt_to_income
        + 0.000028 * loan_amount
        - 0.000009 * income
        - 0.006 * history
        + 0.34 * delinquencies
        - 0.07 * employment
        + 0.07 * interest_rate
        + np.where(home == "rent", 0.35, np.where(home == "own", -0.28, 0.0))
        + np.where(purpose == "small_business", 0.42, 0.0)
    )
    probability = 1 / (1 + np.exp(-logit))
    defaulted = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "annual_income": income.round(2),
            "loan_amount": loan_amount.round(2),
            "debt_to_income": debt_to_income.round(3),
            "credit_history_months": history.round(0),
            "delinquencies_2y": delinquencies,
            "open_accounts": open_accounts,
            "employment_years": employment.round(1),
            "interest_rate": interest_rate.round(2),
            "home_ownership": home,
            "purpose": purpose,
            "defaulted": defaulted,
        }
    )


def make_fraud_data(n_samples: int = 4500, random_state: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    amount = rng.lognormal(mean=3.85, sigma=1.05, size=n_samples).clip(1, 8500)
    account_age = rng.gamma(shape=4.5, scale=115, size=n_samples).clip(1, 3650)
    merchant_risk = rng.beta(1.7, 5.0, size=n_samples)
    velocity = rng.poisson(lam=1.2 + 2.4 * merchant_risk, size=n_samples).clip(0, 24)
    distance = rng.exponential(scale=55, size=n_samples).clip(0, 9500)
    device_trust = rng.beta(6.0, 2.2, size=n_samples)
    hour = rng.integers(0, 24, size=n_samples)
    is_foreign = rng.binomial(1, 0.12 + 0.12 * (distance > 500), size=n_samples).clip(0, 1)
    channel = rng.choice(["card_present", "ecommerce", "wallet", "bank_transfer"], size=n_samples, p=[0.42, 0.36, 0.16, 0.06])
    category = rng.choice(["grocery", "electronics", "travel", "gaming", "fuel", "luxury"], size=n_samples, p=[0.25, 0.18, 0.13, 0.13, 0.21, 0.10])

    logit = (
        -5.25
        + 0.00045 * amount
        - 0.0013 * account_age
        + 3.2 * merchant_risk
        + 0.18 * velocity
        + 0.00028 * distance
        - 3.0 * device_trust
        + 0.75 * is_foreign
        + np.where((hour < 5) | (hour > 22), 0.45, 0.0)
        + np.where(channel == "ecommerce", 0.42, np.where(channel == "wallet", 0.24, 0.0))
        + np.where(category == "luxury", 0.64, np.where(category == "gaming", 0.35, 0.0))
    )
    probability = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "transaction_amount": amount.round(2),
            "account_age_days": account_age.round(0),
            "merchant_risk_score": merchant_risk.round(3),
            "velocity_1h": velocity,
            "distance_from_home_km": distance.round(1),
            "device_trust_score": device_trust.round(3),
            "hour": hour,
            "is_foreign": is_foreign,
            "channel": channel,
            "merchant_category": category,
            "fraud": fraud,
        }
    )
