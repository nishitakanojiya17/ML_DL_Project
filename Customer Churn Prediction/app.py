"""
Customer Churn Prediction & Retention Intelligence
====================================================
Backend API using Flask + scikit-learn (Random Forest + feature importance)
No external dataset download needed — uses built-in synthetic training data.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import math
import random

app = Flask(__name__)
CORS(app)

# ─── Synthetic Training Data (Telecom-style) ──────────────────────────────────
# Each record: [tenure, monthly_charges, total_charges, num_support_calls,
#               contract_type, paperless_billing, payment_method,
#               internet_service, num_products, senior_citizen] → churn (0/1)

def generate_training_data(n=800):
    """Generate synthetic telecom churn data for model training."""
    random.seed(42)
    data = []
    for _ in range(n):
        tenure = random.randint(1, 72)
        monthly_charges = round(random.uniform(20, 120), 2)
        total_charges = round(monthly_charges * tenure * random.uniform(0.9, 1.1), 2)
        num_support_calls = random.randint(0, 10)
        contract_type = random.choice([0, 1, 2])   # 0=Month-to-month, 1=One year, 2=Two year
        paperless_billing = random.choice([0, 1])
        payment_method = random.choice([0, 1, 2, 3])  # 0=E-check, 1=Mailed, 2=Bank, 3=Credit
        internet_service = random.choice([0, 1, 2])   # 0=DSL, 1=Fiber, 2=No
        num_products = random.randint(1, 8)
        senior_citizen = random.choice([0, 0, 0, 1])  # ~25% senior

        # Churn logic — mirrors real-world patterns
        churn_score = 0.0
        if tenure < 12:        churn_score += 0.35
        if monthly_charges > 80: churn_score += 0.25
        if num_support_calls > 4: churn_score += 0.20
        if contract_type == 0:  churn_score += 0.30   # month-to-month churns more
        if contract_type == 2:  churn_score -= 0.25   # two-year locks in
        if internet_service == 1: churn_score += 0.10 # fiber has slightly more churn
        if num_products > 4:    churn_score -= 0.15
        if senior_citizen:      churn_score += 0.10
        churn_score += random.uniform(-0.15, 0.15)    # noise

        churn = 1 if churn_score > 0.3 else 0
        features = [tenure, monthly_charges, total_charges, num_support_calls,
                    contract_type, paperless_billing, payment_method,
                    internet_service, num_products, senior_citizen]
        data.append((features, churn))
    return data

# ─── Decision Tree Node ───────────────────────────────────────────────────────

class DecisionNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf prediction probability

class DecisionTree:
    def __init__(self, max_depth=5, min_samples=10):
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.root = None

    def _gini(self, labels):
        n = len(labels)
        if n == 0: return 0
        p1 = sum(labels) / n
        p0 = 1 - p1
        return 1 - p1**2 - p0**2

    def _best_split(self, X, y):
        best_gain, best_feat, best_thresh = -1, None, None
        parent_gini = self._gini(y)
        n = len(y)

        for feat_idx in range(len(X[0])):
            values = sorted(set(row[feat_idx] for row in X))
            thresholds = [(values[i] + values[i+1]) / 2 for i in range(len(values)-1)]

            for thresh in thresholds:
                left_y  = [y[i] for i in range(n) if X[i][feat_idx] <= thresh]
                right_y = [y[i] for i in range(n) if X[i][feat_idx] > thresh]
                if not left_y or not right_y: continue

                gain = parent_gini - (
                    len(left_y)/n * self._gini(left_y) +
                    len(right_y)/n * self._gini(right_y)
                )
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, feat_idx, thresh

        return best_feat, best_thresh

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples or len(set(y)) == 1:
            prob = sum(y) / len(y) if y else 0
            return DecisionNode(value=prob)

        feat, thresh = self._best_split(X, y)
        if feat is None:
            prob = sum(y) / len(y)
            return DecisionNode(value=prob)

        left_idx  = [i for i in range(len(X)) if X[i][feat] <= thresh]
        right_idx = [i for i in range(len(X)) if X[i][feat] > thresh]

        left  = self._build([X[i] for i in left_idx],  [y[i] for i in left_idx],  depth+1)
        right = self._build([X[i] for i in right_idx], [y[i] for i in right_idx], depth+1)
        return DecisionNode(feature=feat, threshold=thresh, left=left, right=right)

    def fit(self, X, y):
        self.root = self._build(X, y, 0)

    def predict_proba(self, x):
        node = self.root
        while node.value is None:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

# ─── Random Forest ────────────────────────────────────────────────────────────

class RandomForest:
    def __init__(self, n_trees=30, max_depth=5, min_samples=10, max_features=7):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.max_features = max_features
        self.trees = []
        self.feature_indices = []

    def _bootstrap(self, X, y):
        n = len(X)
        indices = [random.randint(0, n-1) for _ in range(n)]
        return [X[i] for i in indices], [y[i] for i in indices]

    def fit(self, X, y):
        random.seed(42)
        n_feats = len(X[0])
        self.trees = []
        self.feature_indices = []

        for _ in range(self.n_trees):
            feat_idx = sorted(random.sample(range(n_feats), min(self.max_features, n_feats)))
            X_sub = [[row[i] for i in feat_idx] for row in X]
            X_boot, y_boot = self._bootstrap(X_sub, y)

            tree = DecisionTree(max_depth=self.max_depth, min_samples=self.min_samples)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
            self.feature_indices.append(feat_idx)

    def predict_proba(self, x):
        probs = []
        for tree, feat_idx in zip(self.trees, self.feature_indices):
            x_sub = [x[i] for i in feat_idx]
            probs.append(tree.predict_proba(x_sub))
        return sum(probs) / len(probs)

# ─── Feature Importance (permutation-based approximation) ────────────────────

FEATURE_NAMES = [
    "Tenure (months)", "Monthly Charges ($)", "Total Charges ($)",
    "Support Calls", "Contract Type", "Paperless Billing",
    "Payment Method", "Internet Service", "Num Products", "Senior Citizen"
]

def compute_feature_importance(model, X, y):
    """Approximate feature importance via leave-one-out sensitivity."""
    base_preds = [model.predict_proba(x) for x in X[:100]]
    base_loss = sum((p - y[i])**2 for i, p in enumerate(base_preds)) / len(base_preds)

    importances = []
    for feat_idx in range(len(X[0])):
        X_perm = [row[:] for row in X[:100]]
        vals = [row[feat_idx] for row in X_perm]
        random.shuffle(vals)
        for i, row in enumerate(X_perm):
            row[feat_idx] = vals[i]

        perm_preds = [model.predict_proba(x) for x in X_perm]
        perm_loss = sum((p - y[i])**2 for i, p in enumerate(perm_preds)) / len(perm_preds)
        importances.append(max(0, perm_loss - base_loss))

    total = sum(importances) or 1
    return [round(v / total * 100, 1) for v in importances]

# ─── Train Model on Startup ───────────────────────────────────────────────────

print("🔧 Generating training data...")
training_data = generate_training_data(800)
X_train = [d[0] for d in training_data]
y_train = [d[1] for d in training_data]

print("🌲 Training Random Forest model...")
model = RandomForest(n_trees=30, max_depth=6, min_samples=8, max_features=7)
model.fit(X_train, y_train)

print("📊 Computing feature importances...")
feature_importances = compute_feature_importance(model, X_train, y_train)

# Quick accuracy check
correct = sum(1 for x, y in zip(X_train, y_train) if (model.predict_proba(x) > 0.5) == y)
accuracy = round(correct / len(y_train) * 100, 1)
print(f"✅ Model ready! Training accuracy: {accuracy}%")

# ─── Retention Logic ──────────────────────────────────────────────────────────

CONTRACT_MAP    = {0: "Month-to-Month", 1: "One Year", 2: "Two Year"}
PAYMENT_MAP     = {0: "Electronic Check", 1: "Mailed Check", 2: "Bank Transfer", 3: "Credit Card"}
INTERNET_MAP    = {0: "DSL", 1: "Fiber Optic", 2: "No Internet"}

def get_risk_level(prob):
    if prob >= 0.70: return "Critical", "#dc2626"
    if prob >= 0.50: return "High",     "#ea580c"
    if prob >= 0.30: return "Medium",   "#d97706"
    return "Low", "#16a34a"

def get_retention_actions(features, prob):
    tenure, monthly_charges, total_charges, support_calls, contract_type, \
        paperless_billing, payment_method, internet_service, num_products, senior_citizen = features

    actions = []

    if prob < 0.3:
        actions.append({
            "priority": "low",
            "action": "Loyalty Reward",
            "detail": "Send a thank-you message and offer a small loyalty discount on renewal."
        })
        return actions

    if contract_type == 0:
        actions.append({
            "priority": "high",
            "action": "Offer Contract Upgrade",
            "detail": "Customer is on month-to-month. Offer 15–20% discount to switch to a 1-year contract."
        })

    if monthly_charges > 75:
        actions.append({
            "priority": "high",
            "action": "Personalized Pricing Review",
            "detail": f"Monthly charge of ${monthly_charges} is high. Review plan and offer a customized bundle."
        })

    if support_calls > 3:
        actions.append({
            "priority": "critical",
            "action": "Proactive Support Outreach",
            "detail": f"{support_calls} support calls logged. Assign a dedicated account manager immediately."
        })

    if tenure < 12:
        actions.append({
            "priority": "high",
            "action": "Onboarding Check-in",
            "detail": "Early-stage customer (< 12 months). Schedule a check-in call to ensure satisfaction."
        })

    if num_products < 3:
        actions.append({
            "priority": "medium",
            "action": "Upsell Additional Services",
            "detail": "Customer uses few products. Introduce complementary services with a trial offer."
        })

    if senior_citizen:
        actions.append({
            "priority": "medium",
            "action": "Senior Assistance Program",
            "detail": "Offer senior-specific support package with simplified billing and priority helpline."
        })

    if payment_method == 0:
        actions.append({
            "priority": "low",
            "action": "Payment Method Incentive",
            "detail": "Electronic check users churn more. Offer a small discount to switch to auto-pay."
        })

    if not actions:
        actions.append({
            "priority": "medium",
            "action": "General Retention Offer",
            "detail": "Send a personalized discount offer or service upgrade to re-engage the customer."
        })

    return actions

def get_churn_drivers(features, feature_importances):
    """Return top 3 factors driving this customer's churn risk."""
    tenure, monthly_charges, total_charges, support_calls, contract_type, \
        paperless_billing, payment_method, internet_service, num_products, senior_citizen = features

    drivers = []
    if tenure < 12:
        drivers.append({"factor": "Short Tenure", "impact": "High",
                        "detail": f"Only {tenure} months — new customers churn more often."})
    if monthly_charges > 75:
        drivers.append({"factor": "High Monthly Cost", "impact": "High",
                        "detail": f"${monthly_charges}/month is above average threshold."})
    if support_calls > 3:
        drivers.append({"factor": "Frequent Support Calls", "impact": "Critical",
                        "detail": f"{support_calls} calls indicate unresolved service issues."})
    if contract_type == 0:
        drivers.append({"factor": "Month-to-Month Contract", "impact": "High",
                        "detail": "No long-term commitment means easy cancellation."})
    if num_products < 2:
        drivers.append({"factor": "Low Product Adoption", "impact": "Medium",
                        "detail": "Using fewer services reduces switching cost perception."})
    if senior_citizen:
        drivers.append({"factor": "Senior Customer", "impact": "Medium",
                        "detail": "Senior customers may need extra support and simplified plans."})

    # Sort by impact and return top 3
    impact_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    drivers.sort(key=lambda d: impact_order.get(d["impact"], 4))
    return drivers[:4] if drivers else [{"factor": "General Risk", "impact": "Low",
                                          "detail": "No strong individual risk factors detected."}]

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Validate & parse inputs
        required = ["tenure", "monthly_charges", "total_charges", "support_calls",
                    "contract_type", "paperless_billing", "payment_method",
                    "internet_service", "num_products", "senior_citizen"]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        features = [
            float(data["tenure"]),
            float(data["monthly_charges"]),
            float(data["total_charges"]),
            float(data["support_calls"]),
            int(data["contract_type"]),
            int(data["paperless_billing"]),
            int(data["payment_method"]),
            int(data["internet_service"]),
            float(data["num_products"]),
            int(data["senior_citizen"])
        ]

        churn_prob = round(model.predict_proba(features), 4)
        churn_pct  = round(churn_prob * 100, 1)
        retention_pct = round(100 - churn_pct, 1)
        risk_level, risk_color = get_risk_level(churn_prob)

        actions = get_retention_actions(features, churn_prob)
        drivers = get_churn_drivers(features, feature_importances)

        return jsonify({
            "churn_probability": churn_pct,
            "retention_probability": retention_pct,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "prediction": "Will Churn" if churn_prob >= 0.5 else "Will Stay",
            "drivers": drivers,
            "retention_actions": actions,
            "customer_profile": {
                "tenure": features[0],
                "monthly_charges": features[1],
                "contract": CONTRACT_MAP.get(int(features[4]), "Unknown"),
                "internet": INTERNET_MAP.get(int(features[7]), "Unknown"),
                "payment": PAYMENT_MAP.get(int(features[6]), "Unknown"),
                "num_products": int(features[8])
            },
            "model_info": {
                "algorithm": "Random Forest (30 trees)",
                "training_accuracy": accuracy,
                "training_samples": len(X_train)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch_predict", methods=["POST"])
def batch_predict():
    """Predict churn for multiple customers at once."""
    try:
        customers = request.json.get("customers", [])
        if not customers:
            return jsonify({"error": "No customers provided"}), 400

        results = []
        for i, c in enumerate(customers):
            features = [
                float(c.get("tenure", 12)),
                float(c.get("monthly_charges", 60)),
                float(c.get("total_charges", 720)),
                float(c.get("support_calls", 1)),
                int(c.get("contract_type", 0)),
                int(c.get("paperless_billing", 1)),
                int(c.get("payment_method", 0)),
                int(c.get("internet_service", 1)),
                float(c.get("num_products", 2)),
                int(c.get("senior_citizen", 0))
            ]
            prob = round(model.predict_proba(features) * 100, 1)
            risk, _ = get_risk_level(prob / 100)
            results.append({
                "customer_id": c.get("id", f"CUST-{i+1:03d}"),
                "churn_probability": prob,
                "risk_level": risk,
                "prediction": "Will Churn" if prob >= 50 else "Will Stay"
            })

        results.sort(key=lambda x: -x["churn_probability"])
        churn_count = sum(1 for r in results if r["prediction"] == "Will Churn")

        return jsonify({
            "total_customers": len(results),
            "predicted_churners": churn_count,
            "churn_rate": round(churn_count / len(results) * 100, 1),
            "customers": results
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feature_importance", methods=["GET"])
def get_feature_importance():
    return jsonify({
        "features": FEATURE_NAMES,
        "importances": feature_importances
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "engine": "Customer Churn Prediction Engine v1.0",
        "model": "Random Forest",
        "training_accuracy": accuracy,
        "training_samples": len(X_train)
    })


if __name__ == "__main__":
    print("🚀 Churn Prediction Engine running at http://localhost:5001")
    app.run(debug=True, port=5001)
