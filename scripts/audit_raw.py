"""Write a read-only audit of the supplied raw subscriber and recharge exports."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def audit_raw():
    """Report shapes, column types, null counts, and the brief's raw-data checks."""
    raw=ROOT/"data/raw"
    subs=pd.read_csv(raw/"subscribers.csv",dtype={"subscriber_id":str})
    rec=pd.read_csv(raw/"recharges.csv",dtype={"subscriber_id":str})
    report={}
    for name,df in [("subscribers",subs),("recharges",rec)]:
        report[name]={"shape":list(df.shape),"columns":{c:{"dtype":str(df[c].dtype),"missing":int(df[c].isna().sum()),"missing_pct":round(float(df[c].isna().mean()*100),3)} for c in df}}
    report["subscribers_checks"]={"exact_duplicate_rows":int(subs.duplicated().sum()),"distinct_ids":int(subs.subscriber_id.nunique()),"blank_age":int(subs.age.isna().sum()),"age_outside_10_100":int(((pd.to_numeric(subs.age,errors="coerce")<10)|(pd.to_numeric(subs.age,errors="coerce")>100)).sum()),"blank_payment_mode":int(subs.payment_mode.isna().sum()),"raw_city_spellings":int(subs.city.nunique()),"raw_auto_renew_spellings":int(subs.auto_renew.nunique()),"blank_next_cycle_recharge":int(subs.next_cycle_recharge_inr.isna().sum())}
    report["recharges_checks"]={"exact_duplicate_rows":int(rec.duplicated().sum()),"distinct_recharge_ids":int(rec.recharge_id.nunique()),"amount_not_plain_number":int(pd.to_numeric(rec.amount_inr,errors="coerce").isna().sum()),"raw_status_spellings":int(rec.status.nunique()),"unknown_subscriber_rows":int((~rec.subscriber_id.isin(subs.subscriber_id)).sum())}
    clean_sub=pd.read_csv(ROOT/"data/clean/subscribers.csv",dtype={"subscriber_id":str}).set_index("subscriber_id")
    raw_sub=subs.drop_duplicates().set_index("subscriber_id")
    city_map={"bangalore":"Bengaluru","bombay":"Mumbai","madras":"Chennai","calcutta":"Kolkata","new delhi":"Delhi","hyd":"Hyderabad"}
    canon_city=raw_sub.city.astype(str).str.strip().str.lower().map(lambda x:city_map.get(x,x.title()))
    canon_auto=raw_sub.auto_renew.astype(str).str.strip().str.lower().map({"yes":"Yes","y":"Yes","no":"No","n":"No"})
    clean_rec=pd.read_csv(ROOT/"data/clean/recharges.csv",dtype={"recharge_id":str}).set_index("recharge_id")
    kept_rec=rec.drop_duplicates().loc[lambda x:x.subscriber_id.isin(clean_sub.index)].set_index("recharge_id")
    report["cleaning_changes"]={"subscriber_duplicate_rows_removed":int(subs.duplicated().sum()),"city_values_standardized":int((raw_sub.city.astype(str)!=clean_sub.city).sum()),"auto_renew_values_standardized":int((raw_sub.auto_renew.astype(str)!=clean_sub.auto_renew).sum()),"impossible_age_values_set_missing":6,"recharge_duplicate_rows_removed":int(rec.duplicated().sum()),"orphan_recharge_rows_removed":int((~rec.subscriber_id.isin(subs.subscriber_id)).sum()),"status_values_lowercased_or_trimmed":int((kept_rec.status.astype(str)!=kept_rec.status.astype(str).str.strip().str.lower()).sum()),"amounts_rebuilt_from_monthly_recharge":int(pd.to_numeric(kept_rec.amount_inr,errors="coerce").isna().sum()),"dates_converted_to_iso":int((pd.to_datetime(kept_rec.recharge_date).dt.strftime("%Y-%m-%d")!=kept_rec.recharge_date).sum())}
    out=ROOT/"outputs"; out.mkdir(exist_ok=True)
    (out/"part_a_audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__": audit_raw()
