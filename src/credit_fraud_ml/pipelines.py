from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class ModelBundle:
    name: str
    pipeline: Pipeline
    threshold: float
    metrics: dict
    feature_names: list[str]
    positive_label: str


def _preprocessor(frame: pd.DataFrame, target: str) -> ColumnTransformer:
    feature_frame = frame.drop(columns=[target])
    numeric = feature_frame.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in feature_frame.columns if column not in numeric]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def _best_threshold(y_true: np.ndarray, probabilities: np.ndarray, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    beta_sq = beta**2
    scores = (1 + beta_sq) * (precision[:-1] * recall[:-1]) / ((beta_sq * precision[:-1]) + recall[:-1] + 1e-9)
    return float(thresholds[int(np.nanargmax(scores))])


def train_bundle(
    frame: pd.DataFrame,
    target: str,
    name: str,
    model_kind: str,
    positive_label: str,
    random_state: int = 42,
) -> ModelBundle:
    x = frame.drop(columns=[target])
    y = frame[target]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    if model_kind == "credit":
        estimator = LogisticRegression(max_iter=1200, class_weight="balanced", solver="lbfgs")
    elif model_kind == "fraud":
        estimator = RandomForestClassifier(
            n_estimators=180,
            max_depth=9,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        estimator = HistGradientBoostingClassifier(max_iter=160, learning_rate=0.06, random_state=random_state)

    pipeline = Pipeline(
        steps=[
            ("preprocess", _preprocessor(frame, target)),
            ("model", estimator),
        ]
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    threshold = _best_threshold(y_test.to_numpy(), probabilities)
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions).tolist()
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
        "threshold": round(threshold, 4),
        "positive_rate": round(float(y.mean()), 4),
        "confusion_matrix": matrix,
        "precision": round(float(report["1"]["precision"]), 4),
        "recall": round(float(report["1"]["recall"]), 4),
        "f1": round(float(report["1"]["f1-score"]), 4),
    }
    return ModelBundle(
        name=name,
        pipeline=pipeline,
        threshold=threshold,
        metrics=metrics,
        feature_names=x.columns.tolist(),
        positive_label=positive_label,
    )


def score_row(bundle: ModelBundle, payload: dict) -> dict:
    frame = pd.DataFrame([payload], columns=bundle.feature_names)
    probability = float(bundle.pipeline.predict_proba(frame)[:, 1][0])
    decision = int(probability >= bundle.threshold)
    return {
        "model": bundle.name,
        "probability": round(probability, 4),
        "risk_percent": round(probability * 100, 2),
        "decision": decision,
        "decision_label": bundle.positive_label if decision else "clear",
        "threshold": round(bundle.threshold, 4),
        "risk_band": risk_band(probability),
        "actions": recommended_actions(bundle.name, probability, decision),
        "signals": explain_payload(bundle.name, payload),
    }


def risk_band(probability: float) -> str:
    if probability >= 0.72:
        return "critical"
    if probability >= 0.48:
        return "high"
    if probability >= 0.25:
        return "watch"
    return "low"


def recommended_actions(model_name: str, probability: float, decision: int) -> list[str]:
    if "Fraud" in model_name:
        if decision:
            return ["Hold transaction", "Trigger step-up verification", "Route to fraud operations queue"]
        if probability > 0.35:
            return ["Allow with monitoring", "Refresh device fingerprint", "Watch next-hour velocity"]
        return ["Approve instantly", "Log as trusted behavioral pattern"]
    if decision:
        return ["Manual underwriter review", "Request income verification", "Offer lower exposure or collateral path"]
    if probability > 0.35:
        return ["Approve with limit guardrails", "Monitor early repayment signals"]
    return ["Approve", "Eligible for faster document-light workflow"]


def explain_payload(model_name: str, payload: dict) -> list[str]:
    signals: list[str] = []
    if "Credit" in model_name:
        if float(payload["debt_to_income"]) > 0.42:
            signals.append("High debt-to-income ratio is pushing credit risk upward.")
        if int(payload["delinquencies_2y"]) > 0:
            signals.append("Recent delinquencies are a negative repayment signal.")
        if float(payload["credit_history_months"]) > 96:
            signals.append("Long credit history is stabilizing the application.")
        if float(payload["annual_income"]) > 90000:
            signals.append("Income strength offsets part of the requested exposure.")
    else:
        if float(payload["merchant_risk_score"]) > 0.55:
            signals.append("Merchant risk score is elevated.")
        if int(payload["velocity_1h"]) >= 5:
            signals.append("Transaction velocity is unusual for a one-hour window.")
        if float(payload["device_trust_score"]) < 0.45:
            signals.append("Device trust is low and needs step-up verification.")
        if int(payload["is_foreign"]) == 1:
            signals.append("Foreign transaction context increases review priority.")
    return signals or ["No single feature is extreme; score comes from the combined pattern."]
