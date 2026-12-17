import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, mean_squared_error, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

cust = pd.read_csv("data/customers.csv")
feat_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X_scaled = StandardScaler().fit_transform(cust[feat_cols])

def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    dmat = cdist(X, X)
    max_intra = max(dmat[np.ix_(labels == c, labels == c)].max() for c in np.unique(labels))
    min_inter = min(
        dmat[np.ix_(labels == c1, labels == c2)].min()
        for c1 in np.unique(labels) for c2 in np.unique(labels) if c1 < c2
    )
    return float(min_inter / max_intra)

k_rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    k_rows.append((k, float(km.inertia_), dunn_index(X_scaled, km.labels_)))

km3 = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_scaled)
cust["segment"] = km3.labels_
pca = PCA(n_components=4, random_state=42).fit(X_scaled)
centroids_2d = pca.transform(km3.cluster_centers_)[:, :2]

# Anomaly Detection on cleaned orders
all_orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
y_anom = all_orders["order_id"].isin(truth_ids).astype(int).to_numpy()

anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X_anom = all_orders[anom_cols].copy()
for c in anom_cols:
    X_anom[c] = X_anom[c].fillna(X_anom[c].median())

val = X_anom["order_value_inr"].to_numpy()
z_pred = (np.abs((val - val.mean()) / val.std()) > 3.0).astype(int)
q1, q3 = np.percentile(val, [25, 75])
iqr_pred = ((val < q1 - 1.5 * (q3 - q1)) | (val > q3 + 1.5 * (q3 - q1))).astype(int)

iso_rows = []
for cont in [0.005, 0.01, 0.02]:
    iso_pred = (IsolationForest(contamination=cont, random_state=42).fit_predict(X_anom) == -1).astype(int)
    iso_rows.append((cont, int(iso_pred.sum()), int((iso_pred & y_anom).sum()),
                     precision_score(y_anom, iso_pred), recall_score(y_anom, iso_pred), f1_score(y_anom, iso_pred)))

# Item-Based Collaborative Filtering
inter = pd.read_csv("data/interactions.csv")
n_users, n_items = 3000, 80
sparsity = 1.0 - len(inter) / (n_users * n_items)
tr_int, te_int = train_test_split(inter, test_size=0.20, random_state=42)

def fit_item_cf(df_ratings: pd.DataFrame):
    mat = np.full((n_users, n_items), np.nan)
    for r in df_ratings.itertuples(index=False):
        mat[r.user_id - 1, r.restaurant_id - 1] = r.rating
    global_mean = float(np.nanmean(mat))
    user_means = np.nanmean(mat, axis=1)
    centred = np.where(np.isnan(mat), 0.0, mat - user_means[:, None])
    norms = np.linalg.norm(centred, axis=0)
    sim = (centred.T @ centred) / np.maximum(norms[:, None] * norms[None, :], 1e-12)
    np.fill_diagonal(sim, 0.0)
    return mat, global_mean, user_means, centred, sim

def predict_cf(u_idx: int, i_idx: int, mat, global_mean, user_means, centred, sim) -> float:
    if np.isnan(user_means[u_idx]):
        return global_mean
    rated_mask = ~np.isnan(mat[u_idx])
    pos_sim_mask = rated_mask & (sim[:, i_idx] > 0)
    cand_items = np.where(pos_sim_mask)[0]
    if len(cand_items) == 0:
        return float(user_means[u_idx])
    # Top 10 by highest similarity, ties broken by smaller restaurant_id (index)
    order = sorted(cand_items, key=lambda idx: (-sim[idx, i_idx], idx))[:10]
    sims = sim[order, i_idx]
    cents = centred[u_idx, order]
    return float(user_means[u_idx] + np.sum(sims * cents) / np.sum(np.abs(sims)))

mat_tr, g_mean, u_means, cent_tr, sim_tr = fit_item_cf(tr_int)
y_true_cf = te_int["rating"].to_numpy()
rmse_global = float(np.sqrt(mean_squared_error(y_true_cf, np.full_like(y_true_cf, g_mean, dtype=float))))
preds_cf = [predict_cf(r.user_id - 1, r.restaurant_id - 1, mat_tr, g_mean, u_means, cent_tr, sim_tr) for r in te_int.itertuples(index=False)]
rmse_cf = float(np.sqrt(mean_squared_error(y_true_cf, preds_cf)))

# Full refit for Top-5 recommendations (users 1, 2, 3)
mat_full, g_full, u_full, cent_full, sim_full = fit_item_cf(inter)
top5_lists = {}
for uid in [1, 2, 3]:
    u_idx = uid - 1
    unrated = [i for i in range(n_items) if np.isnan(mat_full[u_idx, i])]
    scored = [(i + 1, round(predict_cf(u_idx, i, mat_full, g_full, u_full, cent_full, sim_full), 6)) for i in unrated]
    scored.sort(key=lambda x: (-x[1], x[0]))
    top5_lists[uid] = scored[:5]

report = [
    "# Part C: Customer Segmentation, Anomaly Detection & Recommendation\n",
    f"- **Interaction Matrix Sparsity:** {sparsity:.4f}",
    f"- **Global-Mean Test RMSE:** {rmse_global:.4f} | **Item-Based CF Test RMSE:** {rmse_cf:.4f}",
    f"- **Top-5 Recommendations (Full Refit):** User 1: {[x[0] for x in top5_lists[1]]}, User 2: {[x[0] for x in top5_lists[2]]}, User 3: {[x[0] for x in top5_lists[3]]}\n",
    "## K-Means Clustering (K=2..7)\n",
    "| K | WCSS | Dunn Index |",
    "| ---: | ---: | ---: |",
]
for k, wcss, dunn in k_rows:
    report.append(f"| {k} | {wcss:.2f} | {dunn:.4f} |")

with open("reports/partC_customer_intelligence.md", "w") as f:
    f.write("\n".join(report))

print(f"Part C complete | cf_rmse={rmse_cf:.4f} | user1_top5={[x[0] for x in top5_lists[1]]}")