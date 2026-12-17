import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def _count_missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(df: pd.DataFrame):
    """Execute the 4 required cleaning steps and return (cleaned_df, audit_rows)."""
    audit_rows = [("Raw loaded", len(df), _count_missing(df))]

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()
    audit_rows.append(("Step 1: Drop exact duplicates", len(df), _count_missing(df)))

    # Step 2: Standardise strings
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip()
    df.loc[df["weather"] == "NA", "weather"] = np.nan
    audit_rows.append(("Step 2: Standardise strings & NA", len(df), _count_missing(df)))

    # Step 3: Correct types (currency strings & dual timestamp formats)
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    ts_str = df["order_ts"].astype(str).str.strip()
    is_day_first = ts_str.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed_ts[~is_day_first] = pd.to_datetime(ts_str[~is_day_first], format="%Y-%m-%d %H:%M")
    parsed_ts[is_day_first] = pd.to_datetime(ts_str[is_day_first], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed_ts
    audit_rows.append(("Step 3: Parse currency & timestamps", len(df), _count_missing(df)))

    # Step 4: Remove impossible values
    df = df[(df["items"] >= 1) & (df["distance_km"].isna() | (df["distance_km"] > 0))].copy()
    audit_rows.append(("Step 4: Drop impossible items/distance", len(df), _count_missing(df)))

    return df.reset_index(drop=True), audit_rows


def validate_cleaned_orders(df: pd.DataFrame) -> None:
    assert df.duplicated().sum() == 0, "Duplicate rows remain"
    assert set(df["city"].unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}, "Invalid city values"
    assert (df["items"] >= 1).all(), "Items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "Non-positive distance found"
    assert df["order_ts"].isna().sum() == 0, "Unparsed timestamps found"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), "Timestamp before window"
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), "Timestamp after window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    train = train.copy()
    test = test.copy()
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train["is_value_outlier"] = ((train["order_value_inr"] < low) | (train["order_value_inr"] > high)).astype(int)
    test["is_value_outlier"] = ((test["order_value_inr"] < low) | (test["order_value_inr"] > high)).astype(int)
    return train, test, (low, high)


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    train = train.copy()
    test = test.copy()
    for col in NUMERIC_IMPUTE_COLS:
        med = float(train[col].median())
        train[col] = train[col].fillna(med)
        test[col] = test[col].fillna(med)
    mode_weather = str(train["weather"].mode()[0])
    train["weather"] = train["weather"].fillna(mode_weather)
    test["weather"] = test["weather"].fillna(mode_weather)

    assert int(train[MISSING_COLS].isna().sum().sum()) == 0
    assert int(test[MISSING_COLS].isna().sum().sum()) == 0
    return train, test