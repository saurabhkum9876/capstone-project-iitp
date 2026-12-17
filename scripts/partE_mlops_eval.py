import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_DRIFT_COLS = [
    ("items", True),
    ("order_value_inr", True),
    ("distance_km", True),
    ("prep_time_min", True),
    ("rider_load", True),
    ("promo_used", True),
]


def _psi_from_shares(exp_share: np.ndarray, act_share: np.ndarray) -> float:
    exp_s = np.where(exp_share == 0, 1e-4, exp_share)
    act_s = np.where(act_share == 0, 1e-4, act_share)
    return float(np.sum((act_s - exp_s) * np.log(act_s / exp_s)))


def _status(psi: float) -> str:
    if psi < 0.10:
        return "no drift"
    if psi <= 0.20:
        return "monitor"
    return "significant drift"


def compute_drift_report(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[dict]:
    results = []
    for col, is_feat in NUMERIC_DRIFT_COLS:
        ref_v = ref_df[col].dropna().to_numpy()
        cur_v = cur_df[col].dropna().to_numpy()
        ks_stat, ks_p = ks_2samp(ref_v, cur_v)

        edges = np.unique(np.quantile(ref_v, np.linspace(0.0, 1.0, 11)))
        if len(edges) <= 2:
            n_bins = 1
            psi = 0.0
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
            n_bins = len(edges) - 1
            exp_counts, _ = np.histogram(ref_v, bins=edges)
            act_counts, _ = np.histogram(cur_v, bins=edges)
            psi = _psi_from_shares(exp_counts / len(ref_v), act_counts / len(cur_v))

        results.append({
            "feature": col,
            "model_feature": "yes" if is_feat else "not a model feature",
            "bins": n_bins,
            "ks_stat": round(float(ks_stat), 4),
            "ks_p": round(float(ks_p), 4),
            "psi": round(psi, 4),
            "status": _status(psi),
        })

    # Weather 4-category PSI (clear, rain, heavy_rain, missing)
    cats = ["clear", "rain", "heavy_rain", "missing"]
    ref_w = ref_df["weather"].fillna("missing").astype(str)
    cur_w = cur_df["weather"].fillna("missing").astype(str)
    exp_w = np.array([(ref_w == c).mean() for c in cats])
    act_w = np.array([(cur_w == c).mean() for c in cats])
    w_psi = _psi_from_shares(exp_w, act_w)
    results.append({
        "feature": "weather (4-cat)",
        "model_feature": "yes",
        "bins": 4,
        "ks_stat": None,
        "ks_p": None,
        "psi": round(w_psi, 4),
        "status": _status(w_psi),
    })
    return results