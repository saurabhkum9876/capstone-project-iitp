import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Decision documented in leakage register:
# prep_time_min (kitchen's quoted prep time) and rider_load (live fleet dispatch load)
# are system state inputs available at checkout/order placement and kept as features.
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
    "promo_used", "rating", "avg_prep_min", "price_tier",
    "hour", "is_peak_hour", "hour_sin", "hour_cos",
    "restaurant_freq", "dist_x_rain", "dist_bin"
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine"]
ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df: pd.DataFrame, freq_counts: dict, restaurants_path: str = "data/restaurants.csv") -> pd.DataFrame:
    out = df.copy()
    rest = pd.read_csv(restaurants_path)
    out = out.merge(rest, on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour
    out["is_peak_hour"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"].fillna(0) * is_rain
    out["dist_bin"] = pd.cut(
        out["distance_km"].fillna(-1),
        bins=[-2, 0, 3.0, 7.0, 100.0],
        labels=[0, 1, 2, 3]
    ).astype(int)

    return out[ALL_MODEL_FEATURES]


def make_preprocessor(drop_first: bool = True) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])