from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_fraud_ml import get_model_hub


def test_credit_scoring_contract():
    hub = get_model_hub()
    result = hub.score_credit(
        {
            "annual_income": 72000,
            "loan_amount": 20000,
            "debt_to_income": 0.36,
            "credit_history_months": 84,
            "delinquencies_2y": 1,
            "open_accounts": 8,
            "employment_years": 4.5,
            "interest_rate": 13.1,
            "home_ownership": "rent",
            "purpose": "debt_consolidation",
        }
    )
    assert 0 <= result["probability"] <= 1
    assert result["risk_band"] in {"low", "watch", "high", "critical"}
    assert result["actions"]


def test_fraud_scoring_contract():
    hub = get_model_hub()
    result = hub.score_fraud(
        {
            "transaction_amount": 950,
            "account_age_days": 120,
            "merchant_risk_score": 0.68,
            "velocity_1h": 6,
            "distance_from_home_km": 850,
            "device_trust_score": 0.38,
            "hour": 2,
            "is_foreign": 1,
            "channel": "ecommerce",
            "merchant_category": "luxury",
        }
    )
    assert 0 <= result["probability"] <= 1
    assert result["threshold"] > 0
    assert result["signals"]
