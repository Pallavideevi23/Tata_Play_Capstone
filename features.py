"""Shared feature engineering for the Tata Play churn project."""
from datetime import date
import pandas as pd

SNAPSHOT = date(2026, 3, 31)
NUMERIC_FEATURES = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKAGE_FEATURES = ["closure_request_logged", "next_cycle_recharge_inr"]


def add_recharge_features(subscribers, recharges):
    """Return subscriber rows with six-month recharge counts and last-success recency."""
    subs = subscribers.copy()
    rec = recharges.copy()
    rec["recharge_date"] = pd.to_datetime(rec["recharge_date"])
    rec = rec[rec["recharge_date"] <= pd.Timestamp(SNAPSHOT)]
    counts = rec.pivot_table(index="subscriber_id", columns="status", values="recharge_id", aggfunc="count", fill_value=0)
    subs["n_success_6m"] = subs["subscriber_id"].map(counts.get("success", pd.Series(dtype=float))).fillna(0).astype(int)
    subs["n_failed_6m"] = subs["subscriber_id"].map(counts.get("failed", pd.Series(dtype=float))).fillna(0).astype(int)
    last = rec.loc[rec.status.eq("success")].groupby("subscriber_id")["recharge_date"].max()
    if last.empty:
        last_dates = pd.Series(pd.NaT, index=subs.index, dtype="datetime64[ns]")
    else:
        last_dates = subs["subscriber_id"].map(last)
    subs["recency_days"] = (pd.Timestamp(SNAPSHOT) - last_dates).dt.days
    return subs


def build_feature_row(connection, subscriber_id):
    """Read one subscriber and derive its prediction-time features from SQLite."""
    subs = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", connection, params=(subscriber_id,))
    if subs.empty:
        raise KeyError(f"Unknown subscriber_id: {subscriber_id}")
    rec = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", connection, params=(subscriber_id,))
    return add_recharge_features(subs, rec)
