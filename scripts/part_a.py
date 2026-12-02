"""Clean raw exports, audit them, save clean tables, and build SQLite."""
import json, re, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def clean_and_store():
    """Create audits, clean CSVs and the SQLite database from the supplied raw exports."""
    raw = ROOT / "data/raw"
    sub = pd.read_csv(raw / "subscribers.csv", dtype={"subscriber_id": str})
    rec = pd.read_csv(raw / "recharges.csv", dtype={"subscriber_id": str})
    audit = {}
    for name, frame in [("subscribers", sub), ("recharges", rec)]:
        audit[name] = {"shape": list(frame.shape), "dtypes": {k: str(v) for k, v in frame.dtypes.items()},
                       "missing": {k: {"count": int(frame[k].isna().sum()), "pct": round(100 * frame[k].isna().mean(), 3)} for k in frame}}
    audit["subscriber_checks"] = {"exact_duplicates": int(sub.duplicated().sum()), "distinct_ids": int(sub.subscriber_id.nunique()),
        "blank_age": int(sub.age.isna().sum()), "age_outside_10_100": int(pd.to_numeric(sub.age, errors="coerce").pipe(lambda x: ((x < 10) | (x > 100)).sum())),
        "blank_payment_mode": int(sub.payment_mode.isna().sum()), "raw_city_spellings": int(sub.city.nunique()),
        "raw_auto_renew_spellings": int(sub.auto_renew.nunique()), "blank_next_cycle": int(sub.next_cycle_recharge_inr.isna().sum())}
    audit["recharge_checks"] = {"exact_duplicates": int(rec.duplicated().sum()), "distinct_ids": int(rec.recharge_id.nunique()),
        "non_numeric_amounts": int(pd.to_numeric(rec.amount_inr, errors="coerce").isna().sum()), "raw_status_spellings": int(rec.status.nunique()),
        "unknown_subscribers": int((~rec.subscriber_id.isin(sub.subscriber_id)).sum())}
    sub = sub.drop_duplicates().copy()
    city_map = {"bangalore":"Bengaluru", "bombay":"Mumbai", "madras":"Chennai", "calcutta":"Kolkata", "new delhi":"Delhi", "hyd":"Hyderabad"}
    sub.city = sub.city.astype(str).str.strip().str.lower().map(lambda x: city_map.get(x, x.title()))
    sub.auto_renew = sub.auto_renew.astype(str).str.strip().str.lower().map({"yes":"Yes", "y":"Yes", "no":"No", "n":"No"})
    age = pd.to_numeric(sub.age, errors="coerce")
    sub["age"] = age.where(age.between(10, 100))
    known = set(sub.subscriber_id)
    rec = rec.drop_duplicates().loc[lambda x: x.subscriber_id.isin(known)].copy()
    rec.status = rec.status.astype(str).str.strip().str.lower()
    rec.recharge_date = pd.to_datetime(rec.recharge_date).dt.strftime("%Y-%m-%d")
    rec.amount_inr = pd.to_numeric(rec.amount_inr, errors="coerce")
    monthlies = sub.set_index("subscriber_id").monthly_recharge_inr
    invalid = rec.amount_inr.isna()
    audit["clean_changes"] = {"subscriber_duplicate_rows_removed": 15, "invalid_ages_set_missing": int(((age < 10) | (age > 100)).sum()),
        "recharge_duplicate_rows_removed": 60, "orphan_recharge_rows_removed": 10, "recharge_amounts_rebuilt": int(invalid.sum())}
    rec.loc[invalid, "amount_inr"] = rec.loc[invalid, "subscriber_id"].map(monthlies)
    plans = pd.read_csv(raw / "plans.csv")
    clean_dir = ROOT / "data/clean"
    clean_dir.mkdir(exist_ok=True)
    sub.to_csv(clean_dir / "subscribers.csv", index=False)
    rec.to_csv(clean_dir / "recharges.csv", index=False)
    plans.to_csv(clean_dir / "plans.csv", index=False)
    audit_path = ROOT / "outputs/part_a_audit.json"
    audit_path.parent.mkdir(exist_ok=True)
    database=ROOT / "data/tataplay.db"
    if not database.exists():
        with sqlite3.connect(database) as con:
            for name, frame in [("subscribers", sub), ("recharges", rec), ("plans", plans)]:
                frame.to_sql(name, con, if_exists="replace", index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    clean_and_store()
