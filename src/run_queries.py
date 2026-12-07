import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/tataplay.db")
SQL_PATH = Path("sql/queries.sql")


def main() -> None:
    raw_sql = SQL_PATH.read_text(encoding="utf-8")
    queries = [q.strip() for q in raw_sql.split(";") if q.strip()]

    with sqlite3.connect(DB_PATH) as conn:
        for idx, query in enumerate(queries, start=1):
            print(f"\n==================== Q{idx} ====================")
            df = pd.read_sql_query(query, conn)
            print(df.to_string(index=False))

            if idx == 2:
                zero_tenure = int((df["tenure_months"] == 0).sum())
                print(f"\nTotal never-recharged subscribers: {len(df)} (tenure_months == 0: {zero_tenure})")
            elif idx == 3:
                rank1_counts = df[df["rnk"] == 1].groupby("city")["subscriber_id"].count()
                print("\nSubscribers with RANK() = 1 per city:")
                print(rank1_counts.to_string())
                print("\nKolkata first four rows:")
                print(df[df["city"] == "Kolkata"].head(4).to_string(index=False))

    # Pandas groupby verification for Q1 (Premium row check)
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    plans = pd.read_csv("data/clean/plans.csv")

    merged = (
        rech[rech["status"] == "success"]
        .merge(subs, on="subscriber_id", how="inner")
        .merge(plans, on="plan_id", how="inner")
    )
    pg = merged.groupby("plan_name").agg(
        total_revenue_inr=("amount_inr", "sum"),
        avg_recharge_inr=("amount_inr", "mean"),
        distinct_subscribers=("subscriber_id", "nunique"),
    )
    print("\n--- Pandas Verification (Premium) ---")
    print(pg.loc[["Premium"]].round(2).to_string())


if __name__ == "__main__":
    main()