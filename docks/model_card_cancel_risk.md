# Model Card: Cancellation-Risk Classifier (`cancel_pipeline.joblib`)

- **Model Details:** Scikit-learn / imbalanced-learn classification `Pipeline` (`cancel-v1.0`) paired with a cost-optimal decision threshold stored in `models/cancel_threshold.json`.
- **Intended Use:** Order-placement risk scoring to trigger proactive confirmation calls (INR 15 cost) and prevent wasted rider dispatches (INR 120 cost) on high-risk orders.
- **Training Data:** 9,568 cleaned orders (~6.5% positive cancellation rate). Post-order variables (`refund_issued`, `delivery_time_min`) are strictly excluded to prevent target leakage.
- **Evaluation Metrics:** Evaluated on 2,392 held-out test orders using PR-AUC, recall, precision, and expected cost per 1,000 orders, alongside per-city fairness slices (Demographic Parity, Equal Opportunity, Selection Ratio).
- **Limitations & Ethical Considerations:** Because base cancellation rates are ~6.5%, false positives occur; automated flags must trigger non-punitive confirmation nudges rather than automatic order rejection, especially for Cash-on-Delivery users.