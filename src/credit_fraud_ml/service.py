from __future__ import annotations

from functools import lru_cache

from .data import make_credit_data, make_fraud_data
from .pipelines import ModelBundle, score_row, train_bundle


class ModelHub:
    def __init__(self) -> None:
        self.credit: ModelBundle = train_bundle(
            make_credit_data(),
            target="defaulted",
            name="Credit Default Risk",
            model_kind="credit",
            positive_label="review_default_risk",
            random_state=42,
        )
        self.fraud: ModelBundle = train_bundle(
            make_fraud_data(),
            target="fraud",
            name="Fraud Transaction Risk",
            model_kind="fraud",
            positive_label="suspected_fraud",
            random_state=7,
        )

    def score_credit(self, payload: dict) -> dict:
        return score_row(self.credit, payload)

    def score_fraud(self, payload: dict) -> dict:
        return score_row(self.fraud, payload)

    def overview(self) -> dict:
        return {
            "credit": self.credit.metrics,
            "fraud": self.fraud.metrics,
        }


@lru_cache(maxsize=1)
def get_model_hub() -> ModelHub:
    return ModelHub()
