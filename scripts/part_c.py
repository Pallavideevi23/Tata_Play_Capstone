"""Build subscriber segments, spending models and revenue-at-risk priority list."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
CLUSTER_FEATURES=["tenure_months","hours_watched_per_week","monthly_recharge_inr"]
SPEND_FEATURES=["monthly_recharge_inr","tenure_months","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d"]


def analyze():
    """Fit K-means and spend models, then save segmentation and priority outputs."""
    out=ROOT/"outputs"; out.mkdir(exist_ok=True)
    df=pd.read_csv(ROOT/"data/clean/subscribers.csv")
    scores=pd.read_csv(out/"test_scores.csv")
    scale=StandardScaler().fit(df[CLUSTER_FEATURES]); z=scale.transform(df[CLUSTER_FEATURES])
    elbow=[]; models={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); models[k]=km
        elbow.append({"k":k,"inertia":km.inertia_,"silhouette":silhouette_score(z,km.labels_)})
    k=4; km=models[k]
    seg=df[["subscriber_id","churned"]].copy(); seg["segment_id"]=km.labels_
    profiles=seg.merge(df,on=["subscriber_id","churned"]).groupby("segment_id").agg(size=("subscriber_id","size"),mean_tenure=("tenure_months","mean"),mean_hours=("hours_watched_per_week","mean"),mean_monthly_recharge=("monthly_recharge_inr","mean"),churn_rate=("churned","mean")).reset_index()
    premium=int(profiles.loc[profiles.mean_monthly_recharge.idxmax(),"segment_id"]); at_risk=int(profiles.loc[profiles.churn_rate.idxmax(),"segment_id"])
    labels={i:("At-Risk Newcomers" if i==at_risk else "Premium Engaged" if i==premium else ["Steady Families","Value Viewers","Growing Subscribers","Established Households"][i%4]) for i in range(k)}
    seg["segment_name"]=seg.segment_id.map(labels)
    seg[["subscriber_id","segment_id","segment_name"]].to_csv(out/"segments.csv",index=False)
    example=np.array([[4,15,520]],dtype=float); ex_scaled=scale.transform(example); dists=np.linalg.norm(km.cluster_centers_-ex_scaled,axis=1); assigned=int(np.argmin(dists)); pred=int(km.predict(ex_scaled)[0])
    corr=df[["hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched"]].corr()
    corr_pairs=[]
    for i,c1 in enumerate(corr.columns):
        for c2 in corr.columns[i+1:]:
            val=float(corr.loc[c1,c2])
            if abs(val)>.9: corr_pairs.append({"feature_1":c1,"feature_2":c2,"correlation":val})
    stable=df[df.churned.eq(0)].copy()
    X=stable[SPEND_FEATURES]; y=stable.next_cycle_recharge_inr.astype(float)
    Xt,Xs,yt,ys=train_test_split(X,y,test_size=.2,random_state=42)
    alphas=[.001,.01,.1,.5,1,2,3,10,30,100]
    ridge_grid=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":alphas},cv=5,scoring="r2").fit(Xt,yt)
    lasso_grid=GridSearchCV(make_pipeline(StandardScaler(),Lasso(max_iter=10000)),{"lasso__alpha":alphas},cv=5,scoring="r2").fit(Xt,yt)
    spend_models={"linear":make_pipeline(StandardScaler(),LinearRegression()).fit(Xt,yt),"ridge":ridge_grid.best_estimator_,"lasso":lasso_grid.best_estimator_}
    spend_metrics={}
    for name,m in spend_models.items():
        p=m.predict(Xs); spend_metrics[name]={"best_alpha":None if name=="linear" else float(ridge_grid.best_params_["ridge__alpha"] if name=="ridge" else lasso_grid.best_params_["lasso__alpha"]),"cv_r2":float(np.mean(cross_val_score(make_pipeline(StandardScaler(),LinearRegression()),Xt,yt,cv=5,scoring="r2"))) if name=="linear" else float(ridge_grid.best_score_ if name=="ridge" else lasso_grid.best_score_),"test_r2":r2_score(ys,p),"mae":mean_absolute_error(ys,p),"rmse":mean_squared_error(ys,p)**.5}
    lasso_coef=spend_models["lasso"].named_steps["lasso"].coef_
    zero_features=[f for f,c in zip(SPEND_FEATURES,lasso_coef) if c==0]
    stability={"linear":[],"ridge":[]}
    for seed in range(5):
        sample=Xt.sample(frac=.8,random_state=seed); target=yt.loc[sample.index]
        lm=make_pipeline(StandardScaler(),LinearRegression()).fit(sample,target)
        rm=make_pipeline(StandardScaler(),Ridge(alpha=30)).fit(sample,target)
        stability["linear"].append(float(lm.named_steps["linearregression"].coef_[SPEND_FEATURES.index("hours_watched_per_week")]))
        stability["ridge"].append(float(rm.named_steps["ridge"].coef_[SPEND_FEATURES.index("hours_watched_per_week")] ))
    stability_std={name:float(np.std(vals,ddof=0)) for name,vals in stability.items()}
    ridge=spend_models["ridge"]
    priority=scores.merge(df[["subscriber_id","churned"]+SPEND_FEATURES],on=["subscriber_id","churned"],how="left")
    priority["predicted_next_recharge_inr"]=ridge.predict(priority[SPEND_FEATURES])
    priority["revenue_at_risk_inr"]=priority.churn_probability*priority.predicted_next_recharge_inr
    priority=priority.merge(seg[["subscriber_id","segment_name"]],on="subscriber_id").sort_values("revenue_at_risk_inr",ascending=False).head(15)
    priority.to_csv(out/"retention_priority.csv",index=False,columns=["subscriber_id","churn_probability","predicted_next_recharge_inr","revenue_at_risk_inr","segment_name","churned"])
    joblib.dump(ridge,out/"spend_model.joblib")
    result={"elbow":elbow,"chosen_k":k,"profiles":profiles.to_dict(orient="records"),"segment_names":labels,"premium_segment":premium,"at_risk_segment":at_risk,"new_subscriber":{"scaled":ex_scaled.tolist()[0],"distances":dists.tolist(),"nearest_segment_id":assigned,"predict_segment_id":pred},"correlation_matrix":corr.to_dict(),"high_correlations":corr_pairs,"spend_split":{"train":len(Xt),"test":len(Xs)},"spend_metrics":spend_metrics,"lasso_zero_coefficients":zero_features,"lasso_coefficients":{f:float(c) for f,c in zip(SPEND_FEATURES,lasso_coef)},"stability_coefficients":stability,"stability_std_population":stability_std,"priority":{"rows":len(priority),"rar_sum":float(priority.revenue_at_risk_inr.sum()),"churned_count":int(priority.churned.sum())}}
    (out/"part_c_metrics.json").write_text(json.dumps(result,indent=2,default=float),encoding="utf-8")


if __name__=="__main__": analyze()
