"""Run the four required SQL queries and save compact result summaries."""
import json, sqlite3
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def run_queries():
    """Execute all SQL statements against the project database and save their report data."""
    sql=(ROOT/"sql/queries.sql").read_text(encoding="utf-8")
    queries=[part.strip() for part in sql.split(";") if part.strip()]
    with sqlite3.connect(ROOT/"data/tataplay.db") as con:
        results=[pd.read_sql_query(q,con) for q in queries]
        # Independent pandas check of the first plan total.
        group=pd.read_sql_query("SELECT p.plan_name, r.amount_inr FROM recharges r JOIN subscribers s USING(subscriber_id) JOIN plans p USING(plan_id) WHERE r.status='success'",con)
    q3=results[2]
    report={"q1":results[0].to_dict(orient="records"),"q1_pandas_check":group.groupby("plan_name").amount_inr.sum().to_dict(),
        "q2":{"rows":len(results[1]),"zero_tenure":int((results[1].tenure_months==0).sum())},
        "q3_rank_one_counts":q3.loc[q3.rank_value.eq(1)].groupby("city").size().to_dict(),
        "q3_kolkata_first_four":q3.loc[q3.city.eq("Kolkata")].head(4).to_dict(orient="records"),
        "q3_row_number_one_counts":q3.loc[q3.row_number_value.eq(1)].groupby("city").size().to_dict(),
        "q4":results[3].to_dict(orient="records")}
    (ROOT/"outputs/part_a_sql_results.json").write_text(json.dumps(report,indent=2,default=float),encoding="utf-8")


if __name__=="__main__": run_queries()
