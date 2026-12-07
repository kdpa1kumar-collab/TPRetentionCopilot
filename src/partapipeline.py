import shutil
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw") if Path("data/raw/subscribers.csv").exists() else Path(".")
CLEAN_DIR = Path("data/clean")
DB_PATH = Path("data/tataplay.db")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def audit_table(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def main() -> None:
    subs_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    rech_raw = pd.read_csv(RAW_DIR / "recharges.csv")
    plans_raw = pd.read_csv(RAW_DIR / "plans.csv")

    # ---------------------------------------------------------
    # TASK 2: AUDIT RAW TABLES
    # ---------------------------------------------------------
    audit_table(subs_raw, "subscribers.csv")
    audit_table(rech_raw, "recharges.csv")

    age_num_raw = pd.to_numeric(subs_raw["age"], errors="coerce")
    outside_age_raw = ((age_num_raw < 10) | (age_num_raw > 100)).sum()

    amt_num_raw = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    non_numeric_amt_raw = amt_num_raw.isna().sum()
    orphan_recharges_raw = (~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()

    print("\n--- Key Raw Audit Metrics ---")
    print(f"subscribers rows: {len(subs_raw):,} | exact duplicates: {subs_raw.duplicated().sum()} | distinct subscriber_id: {subs_raw['subscriber_id'].nunique():,}")
    print(f"blank age: {subs_raw['age'].isna().sum()} | age outside 10-100: {outside_age_raw}")
    print(f"blank payment_mode: {subs_raw['payment_mode'].isna().sum()} | blank next_cycle_recharge_inr: {subs_raw['next_cycle_recharge_inr'].isna().sum()}")
    print(f"distinct raw city: {subs_raw['city'].nunique(dropna=True)} | distinct raw auto_renew: {subs_raw['auto_renew'].nunique(dropna=True)}")
    print(f"recharges rows: {len(rech_raw):,} | exact duplicates: {rech_raw.duplicated().sum()} | distinct recharge_id: {rech_raw['recharge_id'].nunique():,}")
    print(f"non-numeric amount_inr: {non_numeric_amt_raw} | distinct raw status: {rech_raw['status'].nunique(dropna=True)} | orphan subscriber_id rows: {orphan_recharges_raw}")

    # ---------------------------------------------------------
    # TASK 3: CLEAN SUBSCRIBERS (NO IMPUTATION)
    # ---------------------------------------------------------
    subs = subs_raw.drop_duplicates().copy()

    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }
    subs["city"] = (
        subs["city"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(city_map)
    )

    auto_renew_map = {
        "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
        "no": "No", "n": "No", "false": "No", "0": "No",
    }
    subs["auto_renew"] = (
        subs["auto_renew"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(auto_renew_map)
    )

    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    invalid_age_mask = (subs["age"] < 10) | (subs["age"] > 100)
    subs.loc[invalid_age_mask, "age"] = np.nan

    # Verify Task 3 reference numbers
    assert len(subs) == 2400
    assert subs["city"].value_counts().to_dict() == {
        "Mumbai": 524, "Delhi": 436, "Chennai": 391,
        "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156,
    }
    assert subs["auto_renew"].value_counts().to_dict() == {"No": 1355, "Yes": 1045}
    assert subs["age"].isna().sum() == 104
    assert subs["payment_mode"].isna().sum() == 114
    assert int(subs["churned"].sum()) == 514

    # ---------------------------------------------------------
    # TASK 4: CLEAN RECHARGES
    # ---------------------------------------------------------
    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    parsed_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = parsed_amt.isna()
    rebuilt_count = int(bad_amt_mask.sum())

    # Lookup monthly_recharge_inr from subscribers (or via plans if stored on plans)
    if "monthly_recharge_inr" in subs.columns:
        sub_rate = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    else:
        sub_rate = (
            subs[["subscriber_id", "plan_id"]]
            .merge(plans_raw[["plan_id", "monthly_recharge_inr"]], on="plan_id", how="left")
            .set_index("subscriber_id")["monthly_recharge_inr"]
        )

    rech["amount_inr"] = parsed_amt
    rech.loc[bad_amt_mask, "amount_inr"] = rech.loc[bad_amt_mask, "subscriber_id"].map(sub_rate)
    rech["amount_inr"] = rech["amount_inr"].astype(float)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    # Verify Task 4 reference numbers
    assert len(rech) == 12985
    assert rebuilt_count == 364
    assert rech["status"].value_counts().to_dict() == {
        "success": 11442, "failed": 1422, "pending": 121
    }
    assert round(rech.loc[rech["status"] == "success", "amount_inr"].sum()) == 6457573

    # Save clean tables
    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    shutil.copyfile(RAW_DIR / "plans.csv", CLEAN_DIR / "plans.csv")

    # ---------------------------------------------------------
    # TASK 5: STORE IN SQLITE
    # ---------------------------------------------------------
    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_raw.to_sql("plans", conn, if_exists="replace", index=False)

    print("\nPart A cleaning, assertions, and SQLite export succeeded.")


if __name__ == "__main__":
    main()