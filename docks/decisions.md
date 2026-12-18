# Architecture Decision Records & Risk Register

## ADR-001: Embed `build_features` Inside Serialized Pipelines via `FunctionTransformer`
- **Context:** Offline training and FastAPI serving can diverge if feature transformations (cyclical hour encoding, restaurant frequency lookup, rain interactions) are duplicated across scripts.
- **Decision:** Wrap `build_features(df, freq_counts)` inside `sklearn.preprocessing.FunctionTransformer` as step 1 of `eta_pipeline.joblib` and `cancel_pipeline.joblib`.
- **Consequence:** Training-set restaurant frequency counts travel inside the serialized artefact and are never recomputed at inference time, guaranteeing training-serving parity within `1e-9`.

## ADR-002: Optimize Cancellation Threshold via Asymmetric Business Cost on OOF Probabilities
- **Context:** The positive class (`cancelled = 1`) occurs in only ~6.5% of orders, and a missed cancellation costs INR 120 versus INR 15 for a false alarm (8:1 cost ratio).
- **Decision:** Sweep probability thresholds `0.05..0.95` on 5-fold out-of-fold training probabilities to minimize expected cost per 1,000 orders and persist the threshold in `models/cancel_threshold.json`.
- **Consequence:** Operating cost drops substantially compared to the default 0.50 threshold without touching the held-out test set during threshold selection.

## ADR-003: Two-Level Input Guardrail + Similarity Floor for Support RAG
- **Context:** Customer support chat is exposed to prompt injection attacks, out-of-scope queries, and PII leakage.
- **Decision:** Chain deterministic keyword + semantic regex injection filters (`guardrails/input_guard.py`), a ChromaDB cosine similarity threshold floor, and regex PII/domain sanitization (`guardrails/output_guard.py`).
- **Consequence:** Out-of-scope and adversarial queries fail closed with a standardized refusal string while preserving valid policy responses.

## Risk Register
| Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :--- | :--- |
| Covariate shift during monsoon weather or surge | Medium | High | Automated KS + PSI monitoring (`mlops/drift.py`) with PSI > 0.20 retraining trigger |
| City-level selection disparity on rare cancellations | Medium | Medium | Regular fairness slice audits (`reports/partE_serving_and_responsible_ai.md`) and human-in-the-loop review |
| Prompt injection or PII leak in support chat | Low | High | Dual-level input guard + strict output PII/URL allow-list scrubber |