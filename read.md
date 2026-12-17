# Zomato Order Intelligence Platform

End-to-end production machine-learning and support-assistant system covering data auditing, delivery-time (ETA) regression, cost-sensitive cancellation-risk classification, PyTorch neural challenger evaluation, customer segmentation, anomaly detection, collaborative filtering, RAG support assistant with guardrails, and FastAPI serving with MLOps gates and drift monitoring.

## Repository Layout
- `data/`: Synthetic generator (`generate_data.py`), raw datasets, cleaned train/test splits, and `oos_questions.json`.
- `src/`: Reusable cleaning (`cleaning.py`) and feature-engineering (`features.py`) modules.
- `scripts/`: Reproducible stage scripts (`partA_*.py` through `partE_*.py`).
- `models/`: Serialized pipelines (`eta_pipeline.joblib`, `cancel_pipeline.joblib`), PyTorch weights (`cancel_mlp.pt`), and `cancel_threshold.json`.
- `prompts/`: Zero-shot/few-shot triage prompts, RAG prompt, and LLM judge rubric.
- `app/`, `guardrails/`, `mlops/`, `tests/`: FastAPI service, input/output safety filters, release gates, drift/latency monitors, and API parity assertions.
- `reports/`, `experiments/`, `docs/`: Generated Markdown audit reports, `experiment_log.csv`, model cards, ADRs, and `verification_log.md`.

## Data Dictionary (`data/orders.csv`)
| Column | Description |
| :--- | :--- |
| `order_id` | Unique order identifier (`100001`–`112000`; 400 exact duplicate rows in raw file) |
| `customer_id` | Foreign key to `customers.csv` (`1`–`1800`) |
| `restaurant_id` | Foreign key to `restaurants.csv` (`1`–`240`) |
| `order_ts` | Order timestamp (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` in raw file) |
| `city` | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) |
| `items` | Number of items in basket (`0` in 25 dirty rows; `25`–`39` in injected anomalies) |
| `order_value_inr` | Basket total in INR (stored with `"INR "` prefix and commas in 1,200 raw rows) |
| `distance_km` | Restaurant-to-customer distance in km (`-1.0` in 15 dirty rows) |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Active orders assigned to rider at dispatch |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or string `"NA"`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary promo code indicator (`0`/`1`) |
| `delivery_time_min` | Target variable for Stage 1 ETA regression (minutes) |
| `cancelled` | Binary target variable for Stage 2 & 3 cancellation classification (`0`/`1`) |
| `refund_issued` | Post-outcome refund flag (`0`/`1`; excluded due to target leakage) |

### Other Generated Files
- `data/restaurants.csv`: 240 restaurants with `cuisine`, `rating`, `avg_prep_min`, and `price_tier`.
- `data/customers.csv`: 1,800 customers with `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`.
- `data/interactions.csv`: Sparse user-restaurant rating matrix (`user_id`, `restaurant_id`, `rating`).
- `data/tickets.csv`: 600 customer support tickets across 6 categories.
- `data/help_center.json` & `data/golden_set.json`: 18 official policy documents and 16 benchmark QA pairs.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list for the 120 injected abnormal baskets.

## Free-Path Stack Choices
- **Runtime:** Python 3.11 (CPU-only), `scikit-learn`, `xgboost`, `imbalanced-learn`, `shap`, `torch` (CPU wheel), `fastapi`, `chromadb`, `sentence-transformers` (`all-MiniLM-L6-v2`), and `rank-bm25`.
- **LLM / Judge Path:** Deterministic rule/heuristic fallback with exact JSON schemas for triage and judge scoring (zero external API keys required).
- **Containerization:** Standard `Dockerfile` (`python:3.11-slim` + Uvicorn on port `8000`).

## Reproduction Commands (Run from Repository Root)
```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_assistant_eval.py
PYTHONPATH=. python scripts/partE_mlops_eval.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py