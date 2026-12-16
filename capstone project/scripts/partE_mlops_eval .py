import json, os
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
from app.main import app, monitor
from mlops.drift import compute_drift_report

os.makedirs("reports", exist_ok=True)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# 1. 200 simulated API requests for latency distribution & structured logs
complete_test = test.dropna(subset=["distance_km", "prep_time_min", "rider_load", "weather"]).reset_index(drop=True)
with TestClient(app) as client:
    for i in range(200):
        row = complete_test.iloc[i % len(complete_test)].to_dict()
        if i % 2 == 0:
            client.post("/predict/eta", json=row)
        else:
            client.post("/predict/cancel-risk", json=row)

lat_summary = monitor.summary()
sample_logs = open("logs/predictions.jsonl").read().strip().splitlines()[-20:]

# 2. Drift Detection: (a) Unshifted test vs train, (b) Shifted test vs train
drift_unshifted = compute_drift_report(train, test)

shifted = test.copy()
shifted["distance_km"] = shifted["distance_km"] + 4.0
target_hr = int(round(0.25 * len(shifted)))
non_hr_idx = shifted.index[shifted["weather"].fillna("missing") != "heavy_rain"].to_numpy()
cur_hr = int((shifted["weather"] == "heavy_rain").sum())
need_relabel = max(0, target_hr - cur_hr)
rng = np.random.default_rng(42)
chosen_idx = rng.choice(non_hr_idx, size=need_relabel, replace=False)
shifted.loc[chosen_idx, "weather"] = "heavy_rain"
drift_shifted = compute_drift_report(train, shifted)

# 3. Fairness Audit per City at Chosen Threshold
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
thresh = json.load(open("models/cancel_threshold.json"))["threshold"]
probs = cancel_pipe.predict_proba(test)[:, 1]
preds = (probs >= thresh).astype(int)
y_true = test["cancelled"].to_numpy()

fair_rows = []
for city in ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]:
    m = (test["city"] == city).to_numpy()
    yt, yp = y_true[m], preds[m]
    sel_rate = float(yp.mean())
    tp = int(((yt == 1) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fair_rows.append((city, int(yt.sum()), sel_rate, tpr, fpr, prec))

sel_rates = [r[2] for r in fair_rows]
tprs = [r[3] for r in fair_rows]
dp_diff = max(sel_rates) - min(sel_rates)
eo_diff = max(tprs) - min(tprs)
sel_ratio = min(sel_rates) / max(sel_rates) if max(sel_rates) > 0 else 0.0

# 4. Human Oversight Bands (scaled per 1,000 orders)
low_b = probs < thresh
mid_b = (probs >= thresh) & (probs < min(0.85, thresh + 0.25))
high_b = probs >= min(0.85, thresh + 0.25)

report = [
    "# Part E: Serving, MLOps, Monitoring & Responsible AI\n",
    f"- **Latency (200 requests):** P50 = {lat_summary['p50_ms']} ms | P95 = {lat_summary['p95_ms']} ms | P99 = {lat_summary['p99_ms']} ms",
    "- **Why P99 Matters:** In a real-time checkout pipeline calling multiple microservices sequentially, tail latency (P99) dictates worst-case customer drop-offs and SLA timeouts that averages hide.",
    f"- **Fairness Summary:** Demographic Parity Diff = {dp_diff:.4f} | Equal Opportunity Diff = {eo_diff:.4f} | Selection Ratio = {sel_ratio:.4f} ({'FLAGGED < 0.80' if sel_ratio < 0.80 else 'PASS >= 0.80'})\n",
    "## 1. Drift Comparison (Train Reference vs Unshifted Test)\n",
    "| Feature | Model Feature | Bins | KS Stat | KS p-val | PSI | Status |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
]
for r in drift_unshifted:
    report.append(f"| {r['feature']} | {r['model_feature']} | {r['bins']} | {r['ks_stat'] or '-'} | {r['ks_p'] or '-'} | {r['psi']:.4f} | {r['status']} |")

report += [
    "\n## 2. Drift Comparison (Train Reference vs Shifted Test)\n",
    "| Feature | Model Feature | Bins | KS Stat | KS p-val | PSI | Status |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
]
for r in drift_shifted:
    report.append(f"| {r['feature']} | {r['model_feature']} | {r['bins']} | {r['ks_stat'] or '-'} | {r['ks_p'] or '-'} | {r['psi']:.4f} | {r['status']} |")

report += [
    "\n**Retraining Rule:** Trigger an automated retraining pipeline whenever any core model feature exceeds PSI > 0.20 (significant drift) for 48 consecutive hours or rolling 7-day PR-AUC drops by more than 10% below the release-gate baseline. Candidate models must pass all data, model, and fairness gates before canary promotion.\n",
    "## 3. Fairness Audit by City\n",
    "| City | Positives | Selection Rate | TPR | FPR | Precision |",
    "| :--- | ---: | ---: | ---: | ---: | ---: |",
]
for c, pos_c, sr, tpr, fpr, pr in fair_rows:
    report.append(f"| {c} | {pos_c} | {sr:.4f} | {tpr:.4f} | {fpr:.4f} | {pr:.4f} |")

report += [
    "\n## 4. Human Oversight Policy Bands (per 1,000 orders)\n",
    "| Risk Band | Probability Range | Action | Orders / 1,000 | Cost Implication |",
    "| :--- | :--- | :--- | ---: | :--- |",
    f"| Low Risk | `< {thresh:.2f}` | No intervention (standard dispatch) | {low_b.mean()*1000:.1f} | INR 0 intervention cost; absorbs residual FN dispatch loss |",
    f"| Medium Risk | `[{thresh:.2f}, {min(0.85, thresh+0.25):.2f})` | Automated WhatsApp/in-app confirmation prompt | {mid_b.mean()*1000:.1f} | ~INR 2/order messaging cost; prevents false dispatches |",
    f"| High Risk | `>= {min(0.85, thresh+0.25):.2f}` | Proactive human support call before kitchen prep | {high_b.mean()*1000:.1f} | INR 15/call; saves INR 120 wasted rider dispatch per true positive |",
    "\n## 5. Privacy Classification Table\n",
    "| File | Field / Key | Classification | Rationale |",
    "| :--- | :--- | :--- | :--- |",
    "| `orders.csv` | `order_id` | Direct Identifier | Uniquely identifies an order transaction |",
    "| `orders.csv` | `customer_id` | Direct Identifier | Uniquely links to an individual customer account |",
    "| `orders.csv` | `restaurant_id`, `order_ts`, `city` | Quasi-Identifier | Combination can re-identify individuals via spatiotemporal linkage |",
    "| `orders.csv` | `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`, `delivery_time_min`, `cancelled`, `refund_issued` | Non-Identifying | Operational order attributes without direct identity |",
    "| `customers.csv` | `customer_id` | Direct Identifier | Account primary key |",
    "| `customers.csv` | `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Quasi-Identifier | Behavioural profile metrics that could narrow identity in small cohorts |",
    "| `restaurants.csv` | `restaurant_id` | Direct Identifier | Merchant primary key |",
    "| `restaurants.csv` | `cuisine`, `rating`, `avg_prep_min`, `price_tier` | Non-Identifying | Aggregate merchant metadata |",
    "| `interactions.csv` | `user_id`, `restaurant_id` | Direct Identifier | Panel user and merchant identifiers |",
    "| `interactions.csv` | `rating` | Non-Identifying | Numeric feedback score |",
    "| `tickets.csv` | `ticket_id` | Direct Identifier | Support ticket primary key |",
    "| `tickets.csv` | `text`, `category` | Quasi-Identifier | Free-text complaints can inadvertently contain PII |",
    "| `anomaly_truth.csv` | `order_id` | Direct Identifier | Links directly to anomalous order records |",
    "| `help_center.json` | `doc_id`, `text` | Non-Identifying | Public customer policy text |",
    "| `golden_set.json` | `question`, `expected_doc_id` | Non-Identifying | Synthetic evaluation benchmark queries |\n",
    "**Prediction Log Privacy Decision:** Prediction logs (`logs/predictions.jsonl`) store **no user or order identifiers at all**—only UTC timestamp, model version, endpoint, prediction, confidence, and latency—minimizing breach blast radius under GDPR/DPDP data-minimization principles. **Pseudonymisation** replaces direct identifiers with a reversible key/token held separately, whereas **anonymisation** irreversibly strips or aggregates identifiers so re-identification is impossible.\n",
    "## 6. Sample Structured Prediction Logs (20 Lines)\n",
    "```json",
    *sample_logs,
    "```",
]

with open("reports/partE_serving_and_responsible_ai.md", "w") as f:
    f.write("\n".join(report))

print(f"Part E eval complete | P99={lat_summary['p99_ms']}ms | sel_ratio={sel_ratio:.4f}")