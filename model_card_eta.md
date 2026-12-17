# Model Card: Delivery-Time (ETA) Regression (`eta_pipeline.joblib`)

- **Model Details:** Scikit-learn `Pipeline` combining `FunctionTransformer(build_features)`, `ColumnTransformer` (median imputation, standard scaling, one-hot encoding), and `XGBRegressor` (`eta-v1.0`).
- **Intended Use:** Real-time checkout delivery-time estimation (in minutes) for Zomato consumer orders across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune. Not intended for rider payroll calculation or SLA penalty enforcement without human review.
- **Training Data:** 9,568 cleaned orders (80% stratified split of `data/orders.csv`, Jan–Apr 2026) joined with `data/restaurants.csv`.
- **Evaluation Metrics:** Evaluated on 2,392 held-out test orders (`data/test.csv`). Reduces test RMSE by >30% relative to the constant-mean baseline. Error variance increases monotonically across distance bands (`0-3 km`, `3-7 km`, `>7 km`) and is highest when `distance_km` is missing.
- **Limitations & Ethical Considerations:** Predictions degrade during unrecorded extreme weather or missing GPS distance telemetry. Display wider ETA confidence intervals to customers on long-distance (>7 km) orders to avoid broken trust.