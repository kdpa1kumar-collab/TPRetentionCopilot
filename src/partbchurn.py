from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
AS_OF_DATE = pd.Timestamp("2026-03-31")
WINDOW_START = AS_OF_DATE - pd.DateOffset(months=6)
COST_FN = 1200  # Missed churner (lost revenue)
COST_FP = 300   # Needless retention offer

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKAGE_NUMERIC = ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL = ["closure_request_logged"]
TARGET_COL = "churned"


def make_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Create a fresh, unfitted ColumnTransformer without leakage."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def eval_binary_metrics(y_true, y_pred) -> dict:
    """Compute confusion counts, classification metrics, and INR business cost."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(COST_FN * fn + COST_FP * fp)
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cost": total_cost,
    }


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Task 1 & 2(a): Load clean tables & engineer as-of-2026-03-31 features
    # -----------------------------------------------------------------------
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    n_total = len(subscribers)
    n_churn = int(subscribers[TARGET_COL].sum())
    print(f"=== TASK 1: CLASS BALANCE ===")
    print(f"Churners: {n_churn} of {n_total} ({n_churn / n_total:.2%})\n")

    # Normalize recharge date & status columns safely
    date_col = "recharge_date" if "recharge_date" in recharges.columns else [
        c for c in recharges.columns if "date" in c.lower()
    ][0]
    status_col = "status" if "status" in recharges.columns else [
        c for c in recharges.columns if "status" in c.lower()
    ][0]

    recharges[date_col] = pd.to_datetime(recharges[date_col])
    recharges_asof = recharges[recharges[date_col] <= AS_OF_DATE].copy()

    status_lower = recharges_asof[status_col].astype(str).str.strip().str.lower()
    is_success = status_lower.isin(["success", "succeeded", "completed", "paid", "1", "true"])
    is_failed = status_lower.isin(["failed", "failure", "declined", "0", "false"])

    # 6-month window counts up to 2026-03-31
    in_6m = recharges_asof[date_col] >= WINDOW_START
    succ_6m = (
        recharges_asof[in_6m & is_success]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )
    fail_6m = (
        recharges_asof[in_6m & is_failed]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Recency in days from 2026-03-31 to last successful recharge
    last_succ = (
        recharges_asof[is_success]
        .groupby("subscriber_id")[date_col]
        .max()
    )
    recency_days = (AS_OF_DATE - last_succ).dt.days.rename("recency_days")

    df = subscribers.merge(succ_6m, on="subscriber_id", how="left")
    df = df.merge(fail_6m, on="subscriber_id", how="left")
    df = df.merge(recency_days, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

    print("=== TASK 2(a): RECHARGE FEATURE CHECK ===")
    print(f"Missing recency_days count: {df['recency_days'].isna().sum()} (expected: 76)\n")

    # -----------------------------------------------------------------------
    # Task 2(b): Three-way stratified split (60% train / 20% val / 20% test)
    # -----------------------------------------------------------------------
    y = df[TARGET_COL].astype(int)
    X_temp, X_test, y_temp, y_test = train_test_split(
        df, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    print("=== TASK 2(b): SPLIT SIZES ===")
    print(
        f"Train / Val / Test rows: {len(X_train)} / {len(X_val)} / {len(X_test)} | "
        f"Churners: {y_train.sum()} / {y_val.sum()} / {y_test.sum()}\n"
    )

    # -----------------------------------------------------------------------
    # Task 2(c): Leakage experiment
    # -----------------------------------------------------------------------
    print("=== TASK 2(c): LEAKAGE EXPERIMENT ===")
    leaky_pipe = Pipeline(
        steps=[
            (
                "prep",
                make_preprocessor(
                    NUMERIC_FEATURES + LEAKAGE_NUMERIC,
                    CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL,
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    leaky_pipe.fit(X_train[NUMERIC_FEATURES + LEAKAGE_NUMERIC + CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL], y_train)
    leaky_val_pred = leaky_pipe.predict(
        X_val[NUMERIC_FEATURES + LEAKAGE_NUMERIC + CATEGORICAL_FEATURES + LEAKAGE_CATEGORICAL]
    )
    print(
        f"WITH leakage    -> Val Accuracy: {accuracy_score(y_val, leaky_val_pred):.3f}, "
        f"Val Churn F1: {f1_score(y_val, leaky_val_pred):.3f}"
    )

    clean_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    clean_rf_pipe = Pipeline(
        steps=[
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clean_rf_pipe.fit(X_train[clean_cols], y_train)
    clean_val_pred = clean_rf_pipe.predict(X_val[clean_cols])
    print(
        f"WITHOUT leakage -> Val Accuracy: {accuracy_score(y_val, clean_val_pred):.3f}, "
        f"Val Churn F1: {f1_score(y_val, clean_val_pred):.3f}\n"
    )

    # -----------------------------------------------------------------------
    # Task 3: Preprocessing verification (fit on training rows only)
    # -----------------------------------------------------------------------
    print("=== TASK 3: PREPROCESSING WITHOUT LEAKAGE ===")
    prep_check = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_trans = prep_check.fit_transform(X_train[clean_cols])
    X_val_trans = prep_check.transform(X_val[clean_cols])
    X_test_trans = prep_check.transform(X_test[clean_cols])

    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = prep_check.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    learned_mean_tenure = prep_check.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
    full_mean_tenure = df["tenure_months"].mean()

    n_missing_after = (
        np.isnan(X_train_trans.toarray() if hasattr(X_train_trans, "toarray") else X_train_trans).sum()
        + np.isnan(X_val_trans.toarray() if hasattr(X_val_trans, "toarray") else X_val_trans).sum()
        + np.isnan(X_test_trans.toarray() if hasattr(X_test_trans, "toarray") else X_test_trans).sum()
    )
    assert n_missing_after == 0, "Missing values remain after preprocessing!"

    print(f"Output columns after ColumnTransformer: {X_train_trans.shape[1]} (ref: 31)")
    print(f"Learned median age (train): {learned_median_age:.1f} (ref: 38.0)")
    print(f"Scaler mean tenure_months (train): {learned_mean_tenure:.2f} vs full-data mean: {full_mean_tenure:.2f}")
    print(f"Missing values remaining across train/val/test: {n_missing_after}\n")

    # -----------------------------------------------------------------------
    # Task 4: Baseline, simple models, and overfitting depth sweep
    # -----------------------------------------------------------------------
    print("=== TASK 4: BASELINE, SIMPLE MODELS & DEPTH SWEEP ===")
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train[clean_cols], y_train)
    dummy_val_pred = dummy.predict(X_val[clean_cols])
    print(
        f"Majority Baseline -> Val Accuracy: {accuracy_score(y_val, dummy_val_pred):.3f}, "
        f"Val F1: {f1_score(y_val, dummy_val_pred):.3f}"
    )

    lr_base = Pipeline(
        steps=[
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    ).fit(X_train[clean_cols], y_train)
    lr_val_m = eval_binary_metrics(y_val, lr_base.predict(X_val[clean_cols]))
    print(
        f"LogisticRegression -> Val Acc: {lr_val_m['accuracy']:.3f} | "
        f"Prec: {lr_val_m['precision']:.3f} | Rec: {lr_val_m['recall']:.3f} | F1: {lr_val_m['f1']:.3f}"
    )

    dt_unres = Pipeline(
        steps=[
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]
    ).fit(X_train[clean_cols], y_train)
    print(
        f"Unrestricted DecisionTree -> Train Acc: {accuracy_score(y_train, dt_unres.predict(X_train[clean_cols])):.3f} | "
        f"Val F1: {f1_score(y_val, dt_unres.predict(X_val[clean_cols])):.3f}"
    )
    print(
        f"Default RandomForest      -> Train Acc: {accuracy_score(y_train, clean_rf_pipe.predict(X_train[clean_cols])):.3f} | "
        f"Val F1: {f1_score(y_val, clean_val_pred):.3f}\n"
    )

    print("DecisionTree max_depth Sweep:")
    print(f"{'max_depth':>9} | {'Train Acc':>10} | {'Val F1':>8}")
    print("-" * 34)
    for depth in range(1, 11):
        dt_d = Pipeline(
            steps=[
                ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
                ("clf", DecisionTreeClassifier(max_depth=depth, random_state=42)),
            ]
        ).fit(X_train[clean_cols], y_train)
        tr_acc = accuracy_score(y_train, dt_d.predict(X_train[clean_cols]))
        va_f1 = f1_score(y_val, dt_d.predict(X_val[clean_cols]))
        print(f"{depth:>9} | {tr_acc:>10.3f} | {va_f1:>8.3f}")
    print()

    # -----------------------------------------------------------------------
    # Task 5: Tune with 5-fold StratifiedKFold on training rows only
    # -----------------------------------------------------------------------
    print("=== TASK 5: CROSS-VALIDATION TUNING ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid_pipe = Pipeline(
        steps=[
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_param_grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    lr_search = GridSearchCV(lr_grid_pipe, lr_param_grid, scoring="f1", cv=cv, n_jobs=-1)
    lr_search.fit(X_train[clean_cols], y_train)

    rf_grid_pipe = Pipeline(
        steps=[
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]
    )
    rf_param_grid = {
        "clf__n_estimators": [50, 100, 150],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__max_features": [3, 4, 5],
    }
    rf_search = GridSearchCV(rf_grid_pipe, rf_param_grid, scoring="f1", cv=cv, n_jobs=-1)
    rf_search.fit(X_train[clean_cols], y_train)

    n_rf_combos = len(rf_search.cv_results_["params"])
    print(f"LR Grid: {len(lr_search.cv_results_['params'])} combos ({len(lr_search.cv_results_['params']) * 5} fits)")
    print(
        f"  Best LR params: {lr_search.best_params_} | "
        f"CV F1: {lr_search.best_score_:.3f} (std {lr_search.cv_results_['std_test_score'][lr_search.best_index_]:.3f})"
    )
    print(f"RF Grid: {n_rf_combos} combos ({n_rf_combos * 5} fits)")
    print(
        f"  Best RF params: {rf_search.best_params_} | "
        f"CV F1: {rf_search.best_score_:.3f} (std {rf_search.cv_results_['std_test_score'][rf_search.best_index_]:.3f})\n"
    )

    # -----------------------------------------------------------------------
    # Task 6: Threshold optimization on validation set, single test evaluation
    # -----------------------------------------------------------------------
    print("=== TASK 6: COST-BASED THRESHOLD SEARCH & TEST EVALUATION ===")
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    def find_best_threshold(model, X_v, y_v):
        probs = model.predict_proba(X_v)[:, 1]
        best_t, best_cost = None, float("inf")
        for t in thresholds:
            preds = (probs >= t).astype(int)
            c = eval_binary_metrics(y_v, preds)["cost"]
            if c < best_cost:
                best_cost = c
                best_t = float(t)
        return best_t, best_cost

    best_lr_model = lr_search.best_estimator_
    best_rf_model = rf_search.best_estimator_

    lr_thresh, lr_val_cost = find_best_threshold(best_lr_model, X_val[clean_cols], y_val)
    rf_thresh, rf_val_cost = find_best_threshold(best_rf_model, X_val[clean_cols], y_val)

    print(f"Validation Optimal Thresholds -> RF: {rf_thresh:.2f} (INR {rf_val_cost:,}) | LR: {lr_thresh:.2f} (INR {lr_val_cost:,})")

    # Select model strictly using validation cost (lower validation cost wins)
    if rf_val_cost <= lr_val_cost:
        selected_name = "RandomForest"
        selected_model = best_rf_model
        selected_thresh = rf_thresh
    else:
        selected_name = "LogisticRegression"
        selected_model = best_lr_model
        selected_thresh = lr_thresh

    print(f"Selected Model (by validation cost): {selected_name} (threshold={selected_thresh:.2f})\n")

    # Evaluate once on test set
    no_action_cost = COST_FN * int(y_test.sum())
    offer_all_cost = COST_FP * int((1 - y_test).sum())
    print(f"Reference Policies on Test Set -> No Action: INR {no_action_cost:,} | Offer Everybody: INR {offer_all_cost:,}")

    for name, mdl, thr in [
        ("RandomForest", best_rf_model, rf_thresh),
        ("LogisticRegression", best_lr_model, lr_thresh),
    ]:
        test_probs = mdl.predict_proba(X_test[clean_cols])[:, 1]
        test_preds = (test_probs >= thr).astype(int)
        m = eval_binary_metrics(y_test, test_preds)
        print(
            f"{name:<18} (t={thr:.2f}) -> TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']} | "
            f"Prec={m['precision']:.3f}, Rec={m['recall']:.3f}, F1={m['f1']:.3f}, Cost=INR {m['cost']:,}"
        )

    # Verify acceptance bars for selected model
    sel_test_probs = selected_model.predict_proba(X_test[clean_cols])[:, 1]
    sel_test_preds = (sel_test_probs >= selected_thresh).astype(int)
    sel_m = eval_binary_metrics(y_test, sel_test_preds)
    assert sel_m["cost"] <= 0.60 * no_action_cost, f"Cost {sel_m['cost']} exceeds 60% of no-action cost!"
    assert sel_m["recall"] >= 0.55, f"Recall {sel_m['recall']:.3f} < 0.55!"
    assert sel_m["f1"] >= 0.50, f"F1 {sel_m['f1']:.3f} < 0.50!"
    print("\nAll three test-set acceptance bars PASSED.\n")

    # -----------------------------------------------------------------------
    # Task 7: Feature explainability, model persistence & test_scores.csv
    # -----------------------------------------------------------------------
    print("=== TASK 7: FEATURE IMPORTANCES, COEFFICIENTS & ARTIFACTS ===")
    rf_feature_names = best_rf_model.named_steps["prep"].get_feature_names_out()
    rf_importances = pd.Series(
        best_rf_model.named_steps["clf"].feature_importances_, index=rf_feature_names
    ).sort_values(ascending=False)
    print("Top 5 Random Forest Features:")
    for feat, imp in rf_importances.head(5).items():
        print(f"  {feat}: {imp:.4f}")

    lr_feature_names = best_lr_model.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(
        best_lr_model.named_steps["clf"].coef_[0], index=lr_feature_names
    )
    print("\nKey Logistic Regression Coefficients:")
    for key in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days"]:
        if key in lr_coefs:
            print(f"  {key}: {lr_coefs[key]:+.4f}")

    # Persist selected model and verify exact reload reproduction
    model_path = Path("outputs/churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded_model = joblib.load(model_path)

    reloaded_probs = reloaded_model.predict_proba(X_test[clean_cols])[:, 1]
    reloaded_preds = (reloaded_probs >= selected_thresh).astype(int)
    assert np.allclose(sel_test_probs, reloaded_probs), "Reloaded probabilities differ!"
    assert np.array_equal(sel_test_preds, reloaded_preds), "Reloaded binary predictions differ!"
    print(f"\nSaved & verified exact reload reproduction from {model_path}.")

    # Export outputs/test_scores.csv (480 rows)
    scores_df = pd.DataFrame(
        {
            "subscriber_id": X_test["subscriber_id"].values,
            "churn_probability": sel_test_probs,
            "churned": y_test.values,
        }
    )
    assert len(scores_df) == 480
    scores_path = Path("outputs/test_scores.csv")
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {len(scores_df)} rows to {scores_path} with columns {list(scores_df.columns)}.")


if __name__ == "__main__":
    main()