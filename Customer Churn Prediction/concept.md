# 🔮 Customer Churn Prediction & Retention Intelligence

An end-to-end ML system that predicts which customers are likely to churn and
recommends targeted retention actions — built with a pure-Python Random Forest
(no heavy ML dependencies) and a real-time Flask API.

## Project Structure

```
Customer Churn Prediction/
├── app.py          ← Flask backend API + ML model
├── index.html      ← Frontend dashboard (open in browser)
├── requirements.txt
└── concept.md
```

## Tech Stack

| Category       | Tech                                          |
|----------------|-----------------------------------------------|
| Backend        | Python, Flask, Flask-CORS                     |
| ML Model       | Random Forest (pure Python, 30 trees)         |
| Feature Eng.   | Permutation-based feature importance          |
| Retention Logic| Rule-based + risk-scored action engine        |
| Frontend       | Vanilla HTML/CSS/JS · Arc meter · Dark UI     |

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the backend
```bash
python app.py
```
> Server starts at: http://localhost:5001

### 3. Open the frontend
Open `index.html` in your browser (double-click or use VS Code Live Server).

---

## 📡 API Reference

### POST `/api/predict`
Predict churn risk for a single customer.

**Request:**
```json
{
  "tenure": 12,
  "monthly_charges": 75.50,
  "total_charges": 906.00,
  "support_calls": 5,
  "contract_type": 0,
  "paperless_billing": 1,
  "payment_method": 0,
  "internet_service": 1,
  "num_products": 2,
  "senior_citizen": 0
}
```

**Response:**
```json
{
  "churn_probability": 72.4,
  "retention_probability": 27.6,
  "risk_level": "High",
  "prediction": "Will Churn",
  "drivers": [
    { "factor": "Short Tenure", "impact": "High", "detail": "..." }
  ],
  "retention_actions": [
    { "priority": "high", "action": "Offer Contract Upgrade", "detail": "..." }
  ],
  "customer_profile": { "tenure": 12, "contract": "Month-to-Month", ... },
  "model_info": { "algorithm": "Random Forest (30 trees)", "training_accuracy": 81.2 }
}
```

### POST `/api/batch_predict`
Predict churn for multiple customers at once.

**Request:**
```json
{
  "customers": [
    { "id": "C001", "tenure": 5, "monthly_charges": 90, ... },
    { "id": "C002", "tenure": 48, "monthly_charges": 45, ... }
  ]
}
```

### GET `/api/feature_importance`
Returns model feature importances.

### GET `/api/health`
Returns model status and training accuracy.

---

## 🧠 How It Works

1. **Synthetic Data Generation** — 800 telecom-style records with realistic churn patterns
2. **Random Forest Training** — 30 decision trees, each trained on a bootstrap sample with random feature subsets
3. **Prediction** — Ensemble average of all tree probabilities
4. **Risk Scoring** — Low / Medium / High / Critical based on probability thresholds
5. **Driver Analysis** — Rule-based explanation of top contributing risk factors
6. **Retention Actions** — Priority-ranked actions tailored to each customer's profile

## 📊 Risk Levels

| Probability | Risk Level | Recommended Action                  |
|-------------|------------|-------------------------------------|
| ≥ 70%       | Critical   | Immediate intervention required     |
| 50–69%      | High       | Proactive outreach within 48 hours  |
| 30–49%      | Medium     | Scheduled check-in + offer          |
| < 30%       | Low        | Loyalty reward, monitor quarterly   |

## Input Fields

| Field              | Type    | Description                                     |
|--------------------|---------|-------------------------------------------------|
| tenure             | int     | Months as a customer (1–72)                     |
| monthly_charges    | float   | Current monthly bill ($)                        |
| total_charges      | float   | Total billed to date ($)                        |
| support_calls      | int     | Number of support interactions (last 6 months)  |
| contract_type      | int     | 0=Month-to-Month, 1=One Year, 2=Two Year        |
| paperless_billing  | int     | 0=No, 1=Yes                                     |
| payment_method     | int     | 0=E-Check, 1=Mail, 2=Bank Transfer, 3=Credit    |
| internet_service   | int     | 0=DSL, 1=Fiber, 2=None                          |
| num_products       | int     | Number of active services/add-ons               |
| senior_citizen     | int     | 0=No, 1=Yes                                     |

## 🚀 Upgrade Ideas

- [ ] Train on real Kaggle Telco Churn dataset (7,000+ records)
- [ ] Replace Random Forest with XGBoost for higher accuracy
- [ ] Add SHAP values for per-customer explainability
- [ ] Batch CSV upload — paste a customer list, get full churn report
- [ ] Time-series churn trend dashboard (monthly view)
- [ ] Email alerts for customers crossing risk thresholds
- [ ] Deploy to Render / Railway with public URL
