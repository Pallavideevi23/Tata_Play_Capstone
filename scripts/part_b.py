"""Train and evaluate leakage-safe subscriber churn models."""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import add_recharge_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, LEAKAGE_FEATURES


def make_preprocessor(numeric, categorical):
    """Build numeric and categorical transforms that are fitted within a model pipeline."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], verbose_feature_names_out=False)


def evaluate():
    """Run the Part B experiments and save the chosen model and test predictions."""
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    subs = pd.read_csv(ROOT / "data/clean/subscribers.csv")
    recharges = pd.read_csv(ROOT / "data/clean/recharges.csv")
    df = add_recharge_features(subs, recharges)
    y = df.churned.astype(int)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    X["payment_mode"] = X.payment_mode.astype(object)
    X.loc[X.payment_mode.isna(), "payment_mode"] = np.nan
    X_trainval, X_test, y_trainval, y_test, id_trainval, id_test = train_test_split(X, y, df.subscriber_id, test_size=.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(X_trainval, y_trainval, id_trainval, test_size=.25, stratify=y_trainval, random_state=42)
    numeric, categorical = NUMERIC_FEATURES, CATEGORICAL_FEATURES
    pre = make_preprocessor(numeric, categorical)
    # Leakage demonstration: both unavailable columns are included only in this explicitly marked experiment.
    leak_X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES + LEAKAGE_FEATURES].copy()
    leak_X["closure_request_logged"] = leak_X.closure_request_logged.astype(object)
    leak_X.loc[leak_X.closure_request_logged.isna(), "closure_request_logged"] = np.nan
    leak_X["next_cycle_recharge_inr"] = pd.to_numeric(leak_X.next_cycle_recharge_inr, errors="coerce")
    lx_trainval, _, ly_trainval, _, li_trainval, _ = train_test_split(leak_X, y, df.subscriber_id, test_size=.2, stratify=y, random_state=42)
    lx_train, lx_val, ly_train, ly_val = train_test_split(lx_trainval, ly_trainval, test_size=.25, stratify=ly_trainval, random_state=42)
    lp = make_preprocessor(NUMERIC_FEATURES + ["next_cycle_recharge_inr"], CATEGORICAL_FEATURES + ["closure_request_logged"])
    leak_model = Pipeline([("pre", lp), ("model", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(lx_train, ly_train)
    leak_pred = leak_model.predict(lx_val)
    clean_rf = Pipeline([("pre", pre), ("model", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_train, y_train)
    clean_rf_pred = clean_rf.predict(X_val)
    # Preprocessing statistics and missing-value check, fitted on training rows only.
    pre_fit = make_preprocessor(numeric, categorical).fit(X_train)
    transformed = pre_fit.transform(X_train)
    pre_stats = {"output_columns": int(transformed.shape[1]), "median_age": float(pre_fit.named_transformers_["num"].named_steps["imputer"].statistics_[numeric.index("age")]),
                 "scaled_train_mean_tenure": float(pre_fit.named_transformers_["num"].named_steps["scale"].mean_[numeric.index("tenure_months")]),
                 "full_data_mean_tenure": float(X.tenure_months.mean()), "no_missing_after_transform": bool(np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all())}
    baseline = {"accuracy": float(accuracy_score(y_val, np.zeros(len(y_val)))), "f1": float(f1_score(y_val, np.zeros(len(y_val)), zero_division=0))}
    logistic = Pipeline([("pre", make_preprocessor(numeric, categorical)), ("model", LogisticRegression(max_iter=1000))]).fit(X_train, y_train)
    log_val = logistic.predict(X_val)
    tree = Pipeline([("pre", make_preprocessor(numeric, categorical)), ("model", DecisionTreeClassifier(random_state=42))]).fit(X_train, y_train)
    rf = clean_rf
    depth_rows = []
    for depth in range(1, 11):
        model = Pipeline([("pre", make_preprocessor(numeric, categorical)), ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))]).fit(X_train, y_train)
        depth_rows.append({"max_depth": depth, "train_accuracy": accuracy_score(y_train, model.predict(X_train)), "validation_f1": f1_score(y_val, model.predict(X_val), zero_division=0)})
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    log_grid = GridSearchCV(Pipeline([("pre", make_preprocessor(numeric, categorical)), ("model", LogisticRegression(max_iter=1000))]), {"model__C":[.01,.1,1,10,100]}, scoring="f1", cv=folds, n_jobs=1).fit(X_train, y_train)
    rf_grid = GridSearchCV(Pipeline([("pre", make_preprocessor(numeric, categorical)), ("model", RandomForestClassifier(random_state=42))]), {"model__n_estimators":[50,100,150], "model__max_depth":[3,4,5,6,8], "model__max_features":[3,4,5]}, scoring="f1", cv=folds, n_jobs=1).fit(X_train, y_train)
    tuned = {"logistic": log_grid.best_estimator_, "random_forest": rf_grid.best_estimator_}
    threshold_results = {}
    for name, model in tuned.items():
        probs = model.predict_proba(X_val)[:,1]
        costs=[]
        for threshold in np.arange(.10,.901,.05):
            pred = probs >= threshold
            fn = int(((y_val==1)&(~pred)).sum()); fp=int(((y_val==0)&pred).sum())
            costs.append((1200*fn+300*fp, round(float(threshold),2), fn, fp))
        threshold_results[name] = {"threshold": min(costs)[1], "validation_cost": min(costs)[0], "curve": [{"cost":c,"threshold":t,"missed":fn,"needless":fp} for c,t,fn,fp in costs]}
    selected_name = min(threshold_results, key=lambda name: threshold_results[name]["validation_cost"])
    selected = tuned[selected_name]; threshold=threshold_results[selected_name]["threshold"]
    test_results={}
    test_probabilities={}
    for name, model in tuned.items():
        pred = model.predict_proba(X_test)[:,1] >= threshold_results[name]["threshold"]
        tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
        test_results[name]={"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"precision":precision_score(y_test,pred,zero_division=0),"recall":recall_score(y_test,pred,zero_division=0),"f1":f1_score(y_test,pred,zero_division=0),"cost":int(1200*fn+300*fp),"threshold":threshold_results[name]["threshold"]}
        test_probabilities[name]=model.predict_proba(X_test)[:,1]
    pred = test_probabilities[selected_name] >= threshold
    test_scores=pd.DataFrame({"subscriber_id":id_test.to_numpy(),"churn_probability":test_probabilities[selected_name],"churned":y_test.to_numpy()})
    test_scores.to_csv(out/"test_scores.csv",index=False)
    joblib.dump(selected,out/"churn_model.joblib")
    reloaded=joblib.load(out/"churn_model.joblib")
    assert np.array_equal(reloaded.predict(X_test), selected.predict(X_test))
    imp_model=rf_grid.best_estimator_
    names=imp_model.named_steps["pre"].get_feature_names_out()
    importances=imp_model.named_steps["model"].feature_importances_
    top_features=sorted(zip(names,importances),key=lambda p:p[1],reverse=True)[:5]
    coefs=log_grid.best_estimator_.named_steps["model"].coef_[0]
    log_names=log_grid.best_estimator_.named_steps["pre"].get_feature_names_out()
    coef_map=dict(zip(log_names,coefs))
    # report representative numeric coefficient signs
    selected_coef={k:float(coef_map[k]) for k in ["support_calls_90d","tenure_months","n_failed_6m"]}
    result={"rows":{"train":len(X_train),"validation":len(X_val),"test":len(X_test),"train_churn":int(y_train.sum()),"validation_churn":int(y_val.sum()),"test_churn":int(y_test.sum())},
      "class_balance":{"churned":int(y.sum()),"rate":float(y.mean())},"recency_missing":int(df.recency_days.isna().sum()),
      "leakage":{"accuracy":accuracy_score(ly_val,leak_pred),"f1":f1_score(ly_val,leak_pred),"without_accuracy":accuracy_score(y_val,clean_rf_pred),"without_f1":f1_score(y_val,clean_rf_pred)},
      "preprocessing":pre_stats,"baseline":baseline,
      "logistic_validation":{"accuracy":accuracy_score(y_val,log_val),"precision":precision_score(y_val,log_val,zero_division=0),"recall":recall_score(y_val,log_val,zero_division=0),"f1":f1_score(y_val,log_val,zero_division=0)},
      "tree":{"train_accuracy":accuracy_score(y_train,tree.predict(X_train)),"validation_f1":f1_score(y_val,tree.predict(X_val))},"forest":{"train_accuracy":accuracy_score(y_train,rf.predict(X_train)),"validation_f1":f1_score(y_val,rf.predict(X_val))},"depth_sweep":depth_rows,
      "grids":{"logistic":{"combos":len(log_grid.cv_results_["params"]),"fits":len(log_grid.cv_results_["params"])*5,"best_params":log_grid.best_params_,"mean_f1":log_grid.best_score_,"std_f1":log_grid.cv_results_["std_test_score"][log_grid.best_index_]},"random_forest":{"combos":len(rf_grid.cv_results_["params"]),"fits":len(rf_grid.cv_results_["params"])*5,"best_params":rf_grid.best_params_,"mean_f1":rf_grid.best_score_,"std_f1":rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]}},
      "thresholds":threshold_results,"selected_model":selected_name,"test":test_results,"top_forest_features":[{"name":n,"importance":float(v)} for n,v in top_features],"logistic_coefficients":selected_coef,"selected_threshold":threshold,"reloaded_predictions_identical":True}
    (out/"part_b_metrics.json").write_text(json.dumps(result,indent=2,default=float),encoding="utf-8")


if __name__ == "__main__":
    evaluate()
