import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

os.makedirs("outputs", exist_ok=True)

# Load Part A clean data and Part B test predictions
df = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")

# ==============================================================================
# TASK 1: Cluster with K-means
# ==============================================================================
cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler_km = StandardScaler()
X_km_scaled = scaler_km.fit_transform(df[cluster_cols])

print("=== TASK 1: K-MEANS ELBOW & SILHOUETTE ===")
km_models = {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_km_scaled)
    sil = silhouette_score(X_km_scaled, labels)
    km_models[k] = km
    print(f"K={k}: Inertia = {km.inertia_:.1f} | Silhouette = {sil:.3f}")

# ==============================================================================
# TASK 2: Profile, Name, and Assign (Chosen K = 4)
# ==============================================================================
chosen_k = 4
km_final = km_models[chosen_k]
df["segment_id"] = km_final.labels_

profile = (
    df.groupby("segment_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

# Dynamically assign business names based on cluster characteristics
premium_id = profile.loc[profile["mean_recharge"].idxmax(), "segment_id"]
at_risk_id = profile.loc[profile["churn_rate"].idxmax(), "segment_id"]

remaining_ids = [i for i in profile["segment_id"] if i not in (premium_id, at_risk_id)]
# Distinguish remaining two clusters by tenure / engagement
rem_df = profile[profile["segment_id"].isin(remaining_ids)].sort_values("mean_tenure", ascending=False)
loyal_id = rem_df.iloc[0]["segment_id"]
casual_id = rem_df.iloc[1]["segment_id"]

name_map = {
    premium_id: "Premium",
    at_risk_id: "At-Risk",
    loyal_id: "Loyal Core",
    casual_id: "Casual Viewers",
}

profile["segment_name"] = profile["segment_id"].map(name_map)
df["segment_name"] = df["segment_id"].map(name_map)

print("\n=== TASK 2: SEGMENT PROFILES (K=4) ===")
print(profile.to_string(index=False))

# Hand assignment for new subscriber: tenure=4, hours=15, recharge=520
new_sub_raw = np.array([4.0, 15.0, 520.0])
new_sub_scaled = (new_sub_raw - scaler_km.mean_) / scaler_km.scale_

print("\n=== TASK 2: NEW SUBSCRIBER HAND ASSIGNMENT ===")
print("Scaled features:", np.round(new_sub_scaled, 4))
distances = {}
for cid in range(chosen_k):
    centroid = km_final.cluster_centers_[cid]
    dist = np.sqrt(np.sum((new_sub_scaled - centroid) ** 2))
    distances[cid] = dist
    print(f"Distance to Cluster {cid} ({name_map[cid]}): {dist:.4f}")

hand_cluster = min(distances, key=distances.get)
pred_cluster = km_final.predict(new_sub_scaled.reshape(1, -1))[0]
print(f"Hand-assigned cluster: {hand_cluster} ({name_map[hand_cluster]}) | kmeans.predict: {pred_cluster}")
assert hand_cluster == pred_cluster, "Mismatch between hand calculation and kmeans.predict!"

# Save outputs/segments.csv
df[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

# ==============================================================================
# TASK 3: Collinearity & Spend Model (Ridge and Lasso)
# ==============================================================================
corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
corr_matrix = df[corr_cols].corr()
print("\n=== TASK 3(a): CORRELATION MATRIX ===")
print(corr_matrix.round(3))

print("\nPairs with |r| > 0.9:")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        r_val = corr_matrix.iloc[i, j]
        if abs(r_val) > 0.9:
            print(f"  {corr_cols[i]} -- {corr_cols[j]}: {r_val:.3f}")

# Task 3(b): Spend model on retained subscribers (churned == 0)
retained = df[df["churned"] == 0].copy()
spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
X = retained[spend_features]
y = retained["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n=== TASK 3(b): SPEND MODEL (Train={len(X_train)}, Test={len(X_test)}) ===")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# 1. Linear Regression
ols_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
ols_pipe.fit(X_train, y_train)

# 2. Ridge GridSearchCV
ridge_gs = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
)
ridge_gs.fit(X_train, y_train)
best_ridge = ridge_gs.best_estimator_

# 3. Lasso GridSearchCV
lasso_gs = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
    param_grid={"model__alpha": alphas},
    cv=5,
    scoring="r2",
)
lasso_gs.fit(X_train, y_train)
best_lasso = lasso_gs.best_estimator_

for name, pipe, gs in [
    ("LinearRegression", ols_pipe, None),
    ("Ridge", best_ridge, ridge_gs),
    ("Lasso", best_lasso, lasso_gs),
]:
    y_pred = pipe.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    best_a = gs.best_params_["model__alpha"] if gs else "N/A"
    cv_r2 = f"{gs.best_score_:.4f}" if gs else "N/A"
    print(f"{name:16s} | Best alpha: {str(best_a):5s} | CV R2: {cv_r2:6s} | Test R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

# Task 3(c): Zeroed Lasso coefficients
lasso_coefs = pd.Series(best_lasso.named_steps["model"].coef_, index=spend_features)
print("\n=== TASK 3(c): LASSO COEFFICIENTS ===")
print(lasso_coefs.round(4))
zero_feats = lasso_coefs[lasso_coefs == 0].index.tolist()
print("Features driven to exact zero:", zero_feats)

# Task 3(d): Stability experiment across 5 subsamples
hours_idx = spend_features.index("hours_watched_per_week")
ols_hours_coefs = []
ridge30_hours_coefs = []

for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    p_ols = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
    p_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)

    ols_hours_coefs.append(p_ols.named_steps["model"].coef_[hours_idx])
    ridge30_hours_coefs.append(p_ridge.named_steps["model"].coef_[hours_idx])

print("\n=== TASK 3(d): COEFFICIENT STABILITY (hours_watched_per_week) ===")
print(f"LinearRegression std (ddof=0): {np.std(ols_hours_coefs, ddof=0):.4f} | (ddof=1): {np.std(ols_hours_coefs, ddof=1):.4f}")
print(f"Ridge(alpha=30)  std (ddof=0): {np.std(ridge30_hours_coefs, ddof=0):.4f} | (ddof=1): {np.std(ridge30_hours_coefs, ddof=1):.4f}")

# ==============================================================================
# TASK 4: Revenue at Risk
# ==============================================================================
test_merged = test_scores.merge(
    df[["subscriber_id", "segment_name", "churned"] + spend_features],
    on="subscriber_id",
    how="left",
    suffixes=("", "_df"),
)
# Ensure clean churned column if test_scores already contained it
if "churned_df" in test_merged.columns:
    test_merged["churned"] = test_merged["churned_df"]

test_merged["predicted_next_recharge_inr"] = best_ridge.predict(test_merged[spend_features])
test_merged["revenue_at_risk_inr"] = (
    test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]
)

top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)
out_cols = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]
top15[out_cols].to_csv("outputs/retention_priority.csv", index=False)

print("\n=== TASK 4: TOP 15 REVENUE AT RISK ===")
print(top15[out_cols].to_string(index=False))
print(f"Total Revenue at Risk (Top 15): INR {top15['revenue_at_risk_inr'].sum():,.2f}")
print(f"Actual Churned among Top 15:    {int(top15['churned'].sum())} / 15")