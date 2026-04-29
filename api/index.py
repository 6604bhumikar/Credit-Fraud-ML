from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, Response, jsonify, request

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_fraud_ml import get_model_hub


app = Flask(__name__)


DEFAULT_CREDIT = {
    "annual_income": 76000,
    "loan_amount": 18500,
    "debt_to_income": 0.31,
    "credit_history_months": 92,
    "delinquencies_2y": 0,
    "open_accounts": 7,
    "employment_years": 5.4,
    "interest_rate": 12.4,
    "home_ownership": "mortgage",
    "purpose": "debt_consolidation",
}

DEFAULT_FRAUD = {
    "transaction_amount": 430.0,
    "account_age_days": 540,
    "merchant_risk_score": 0.34,
    "velocity_1h": 2,
    "distance_from_home_km": 18.0,
    "device_trust_score": 0.82,
    "hour": 14,
    "is_foreign": 0,
    "channel": "ecommerce",
    "merchant_category": "electronics",
}


def _coerce(form: dict, defaults: dict) -> dict:
    payload = {}
    for key, default in defaults.items():
        value = form.get(key, default)
        if isinstance(default, int):
            payload[key] = int(value)
        elif isinstance(default, float):
            payload[key] = float(value)
        else:
            payload[key] = str(value)
    return payload


@app.get("/health")
def health() -> Response:
    return jsonify({"status": "ok", "service": "credit-fraud-ml"})


@app.post("/api/credit")
def api_credit() -> Response:
    payload = request.get_json(silent=True) or {}
    return jsonify(get_model_hub().score_credit({**DEFAULT_CREDIT, **payload}))


@app.post("/api/fraud")
def api_fraud() -> Response:
    payload = request.get_json(silent=True) or {}
    return jsonify(get_model_hub().score_fraud({**DEFAULT_FRAUD, **payload}))


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    hub = get_model_hub()
    mode = request.form.get("mode", "credit")
    credit_payload = DEFAULT_CREDIT.copy()
    fraud_payload = DEFAULT_FRAUD.copy()
    result = None

    if request.method == "POST" and mode == "credit":
        credit_payload = _coerce(request.form, DEFAULT_CREDIT)
        result = hub.score_credit(credit_payload)
    elif request.method == "POST" and mode == "fraud":
        fraud_payload = _coerce(request.form, DEFAULT_FRAUD)
        result = hub.score_fraud(fraud_payload)

    overview = hub.overview()
    return _page(mode, credit_payload, fraud_payload, result, overview)


def _metric_card(label: str, value: object) -> str:
    return f"<div class='metric'><span>{label}</span><strong>{value}</strong></div>"


def _result_panel(result: dict | None) -> str:
    if not result:
        return "<section class='result empty'><h2>Live Decision</h2><p>Submit a scenario to see the risk band, decision, and analyst actions.</p></section>"
    actions = "".join(f"<li>{action}</li>" for action in result["actions"])
    signals = "".join(f"<li>{signal}</li>" for signal in result["signals"])
    return f"""
    <section class='result {result["risk_band"]}'>
      <h2>{result["model"]}</h2>
      <div class='score'>{result["risk_percent"]}%</div>
      <p class='band'>Band: {result["risk_band"]} | Decision: {result["decision_label"]}</p>
      <h3>Recommended Actions</h3>
      <ul>{actions}</ul>
      <h3>Top Signals</h3>
      <ul>{signals}</ul>
    </section>
    """


def _page(mode: str, credit_payload: dict, fraud_payload: dict, result: dict | None, overview: dict) -> str:
    credit_checked = "checked" if mode == "credit" else ""
    fraud_checked = "checked" if mode == "fraud" else ""
    return f"""
<!doctype html>
<html lang='en'>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1'>
  <title>Credit & Fraud ML Studio</title>
  <style>{CSS}</style>
</head>
<body>
  <main>
    <header class='hero'>
      <div>
        <p class='eyebrow'>Python | Scikit-Learn | Vercel</p>
        <h1>Credit & Fraud ML Studio</h1>
        <p>Real-time credit default and payment fraud scoring with imbalanced-data aware thresholds, analyst actions, and model health metrics.</p>
      </div>
      <aside class='health'>
        {_metric_card("Credit ROC-AUC", overview["credit"]["roc_auc"])}
        {_metric_card("Fraud ROC-AUC", overview["fraud"]["roc_auc"])}
        {_metric_card("Fraud Recall", overview["fraud"]["recall"])}
      </aside>
    </header>

    <section class='workspace'>
      <form method='post' class='panel'>
        <div class='tabs'>
          <label><input type='radio' name='mode' value='credit' {credit_checked}> Credit Risk</label>
          <label><input type='radio' name='mode' value='fraud' {fraud_checked}> Fraud Risk</label>
        </div>
        <div class='grid credit-fields'>
          {credit_fields(credit_payload)}
        </div>
        <div class='grid fraud-fields'>
          {fraud_fields(fraud_payload)}
        </div>
        <button type='submit'>Run Risk Score</button>
      </form>
      {_result_panel(result)}
    </section>

    <section class='api'>
      <h2>API Contract</h2>
      <pre>{json.dumps({"POST /api/credit": DEFAULT_CREDIT, "POST /api/fraud": DEFAULT_FRAUD}, indent=2)}</pre>
    </section>
  </main>
</body>
</html>
"""


def field(name: str, label: str, value: object, input_type: str = "number", step: str = "1") -> str:
    return f"<label>{label}<input name='{name}' type='{input_type}' step='{step}' value='{value}'></label>"


def select(name: str, label: str, value: str, options: list[str]) -> str:
    items = "".join(f"<option value='{option}' {'selected' if option == value else ''}>{option.replace('_', ' ').title()}</option>" for option in options)
    return f"<label>{label}<select name='{name}'>{items}</select></label>"


def credit_fields(payload: dict) -> str:
    return "".join(
        [
            field("annual_income", "Annual Income", payload["annual_income"]),
            field("loan_amount", "Loan Amount", payload["loan_amount"]),
            field("debt_to_income", "Debt To Income", payload["debt_to_income"], step="0.01"),
            field("credit_history_months", "Credit History Months", payload["credit_history_months"]),
            field("delinquencies_2y", "Delinquencies 2Y", payload["delinquencies_2y"]),
            field("open_accounts", "Open Accounts", payload["open_accounts"]),
            field("employment_years", "Employment Years", payload["employment_years"], step="0.1"),
            field("interest_rate", "Interest Rate", payload["interest_rate"], step="0.1"),
            select("home_ownership", "Home Ownership", payload["home_ownership"], ["rent", "mortgage", "own"]),
            select("purpose", "Purpose", payload["purpose"], ["debt_consolidation", "small_business", "medical", "education", "home_improvement"]),
        ]
    )


def fraud_fields(payload: dict) -> str:
    return "".join(
        [
            field("transaction_amount", "Transaction Amount", payload["transaction_amount"], step="0.01"),
            field("account_age_days", "Account Age Days", payload["account_age_days"]),
            field("merchant_risk_score", "Merchant Risk Score", payload["merchant_risk_score"], step="0.01"),
            field("velocity_1h", "Velocity 1H", payload["velocity_1h"]),
            field("distance_from_home_km", "Distance From Home KM", payload["distance_from_home_km"], step="0.1"),
            field("device_trust_score", "Device Trust Score", payload["device_trust_score"], step="0.01"),
            field("hour", "Hour", payload["hour"]),
            select("is_foreign", "Foreign Transaction", str(payload["is_foreign"]), ["0", "1"]),
            select("channel", "Channel", payload["channel"], ["card_present", "ecommerce", "wallet", "bank_transfer"]),
            select("merchant_category", "Merchant Category", payload["merchant_category"], ["grocery", "electronics", "travel", "gaming", "fuel", "luxury"]),
        ]
    )


CSS = """
:root { color-scheme: light; --ink:#14213d; --muted:#5b667a; --line:#d8dee9; --brand:#0f766e; --accent:#b45309; --soft:#f5f7fb; }
* { box-sizing: border-box; }
body { margin:0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; color:var(--ink); background:#f8fafc; }
main { width:min(1180px, 94vw); margin:0 auto; padding:32px 0 48px; }
.hero { min-height:300px; display:grid; grid-template-columns:1.4fr .8fr; gap:28px; align-items:center; border-bottom:1px solid var(--line); }
.eyebrow { color:var(--brand); font-weight:800; text-transform:uppercase; letter-spacing:.08em; font-size:.78rem; }
h1 { font-size:clamp(2.2rem, 5vw, 4.8rem); line-height:.96; margin:.1em 0 .22em; letter-spacing:0; }
h2 { margin:0 0 16px; font-size:1.45rem; }
h3 { margin:18px 0 8px; font-size:.95rem; text-transform:uppercase; color:var(--muted); }
.hero p { max-width:720px; font-size:1.05rem; color:var(--muted); }
.health { display:grid; gap:12px; }
.metric { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px; display:flex; justify-content:space-between; gap:18px; box-shadow:0 12px 30px rgba(15,23,42,.06); }
.metric span { color:var(--muted); }
.metric strong { font-size:1.35rem; }
.workspace { display:grid; grid-template-columns:1.2fr .8fr; gap:24px; padding:28px 0; align-items:start; }
.panel, .result, .api { background:#fff; border:1px solid var(--line); border-radius:8px; padding:22px; box-shadow:0 10px 28px rgba(15,23,42,.05); }
.tabs { display:flex; gap:10px; margin-bottom:18px; flex-wrap:wrap; }
.tabs label { border:1px solid var(--line); border-radius:999px; padding:9px 13px; font-weight:800; cursor:pointer; }
.grid { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:14px; }
label { display:grid; gap:6px; font-size:.86rem; font-weight:700; color:#334155; }
input, select { width:100%; border:1px solid var(--line); border-radius:6px; padding:10px 11px; font:inherit; background:#fff; }
button { margin-top:18px; width:100%; border:0; border-radius:6px; padding:13px 18px; background:var(--brand); color:#fff; font-weight:900; font-size:1rem; cursor:pointer; }
body:has(input[value='credit']:checked) .fraud-fields { display:none; }
body:has(input[value='fraud']:checked) .credit-fields { display:none; }
.score { font-size:4rem; line-height:1; font-weight:950; color:var(--brand); margin:12px 0; }
.result.high .score, .result.critical .score { color:#b91c1c; }
.result.watch .score { color:var(--accent); }
.band { color:var(--muted); font-weight:800; }
ul { padding-left:20px; color:#334155; }
li { margin:6px 0; }
.api pre { overflow:auto; background:#0f172a; color:#e2e8f0; border-radius:8px; padding:16px; font-size:.85rem; }
@media (max-width: 820px) { .hero, .workspace { grid-template-columns:1fr; } .grid { grid-template-columns:1fr; } }
"""
