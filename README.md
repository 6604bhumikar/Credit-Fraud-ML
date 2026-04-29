# Credit & Fraud ML Projects

Python | Scikit-Learn | Streamlit | ML Pipelines

Machine learning projects for credit risk prediction and fraud detection, focused on model evaluation, imbalanced data handling, analyst-friendly decisions, and real-time prediction interfaces.

## Screenshots

![Vercel credit dashboard](docs/screenshots/vercel-credit-dashboard.svg)

![Streamlit portfolio monitor](docs/screenshots/streamlit-monitor.svg)

## What Makes It Professional

- Credit default and transaction fraud pipelines share one reusable Python ML service.
- Synthetic but realistic datasets are generated deterministically for demo, testing, and deployment.
- Imbalanced data handling uses class-weighted estimators and F2 threshold tuning so recall matters more for risky cases.
- Vercel-ready Flask app serves the production web interface and JSON scoring endpoints.
- Streamlit dashboard adds interactive model exploration, scenario testing, and batch portfolio monitoring.
- Predictions include risk bands, recommended actions, and readable signals for analysts.

## Project Structure

```text
api/index.py                    Vercel Flask entrypoint
src/credit_fraud_ml/data.py     Synthetic credit and fraud dataset generators
src/credit_fraud_ml/pipelines.py Scikit-learn training, thresholds, scoring, explanations
src/credit_fraud_ml/service.py  Cached model hub used by Flask and Streamlit
streamlit_app.py                Local Streamlit analytics dashboard
scripts/train_models.py         Writes metrics report
tests/test_service.py           Scoring contract tests
```

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_models.py
streamlit run streamlit_app.py
```

Run the Vercel-compatible Flask app locally:

```bash
python -m flask --app api.index run --debug
```

## Vercel Deployment

This repository includes `vercel.json` and `runtime.txt`. Import the GitHub repository in Vercel and deploy. The Flask app exposes:

- `GET /` for the web scoring studio
- `GET /health` for uptime checks
- `POST /api/credit` for credit default scoring
- `POST /api/fraud` for fraud transaction scoring

Example payload:

```json
{
  "annual_income": 76000,
  "loan_amount": 18500,
  "debt_to_income": 0.31,
  "credit_history_months": 92,
  "delinquencies_2y": 0,
  "open_accounts": 7,
  "employment_years": 5.4,
  "interest_rate": 12.4,
  "home_ownership": "mortgage",
  "purpose": "debt_consolidation"
}
```

## Model Notes

Credit risk uses a class-balanced logistic regression pipeline for a transparent baseline. Fraud detection uses a class-balanced random forest to capture nonlinear velocity, merchant, device, and location patterns. Both models tune the decision threshold with F2 score so the project prioritizes catching risky cases over raw accuracy.
