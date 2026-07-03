"""
aqi_pipeline_dag.py — Airflow DAG | CMP6230 Bidhan K.C
Stages: Data Ingestion -> GE Validation -> Model Development (incl. pre-processing) ->
        Evaluate -> Model Deployment -> Model Monitoring (PSI report only)
"""
from __future__ import annotations
import json, logging, os, sys
from datetime import datetime, timedelta
from pathlib import Path
from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.append(os.path.dirname(__file__))

log = logging.getLogger(__name__)

DATA_PATH   = "/app/data/global_air_pollution_dataset.csv"
MODELS_DIR  = "/app/models"
REPORTS_DIR = "/app/monitoring/reports"
DRIFT_LOG   = "/app/monitoring/drift_log.jsonl"
FEATURES    = ["total_pollution","pm25_ozone_ratio","co_no2_interaction",
               "CO AQI Value","Ozone AQI Value","NO2 AQI Value","PM2.5 AQI Value"]

default_args = {
    "owner": "bidhan_kc",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "email_on_failure": False,
}

# ── 1. DATA INGESTION ──────────────────────────────────────────────────────
def task_data_ingestion(**ctx):
    import pandas as pd
    if not Path(DATA_PATH).exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, nrows=5)
    required = {"CO AQI Value","Ozone AQI Value","NO2 AQI Value","PM2.5 AQI Value","AQI Category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    log.info("Data ingestion validated successfully.")

# ── 2. GREAT EXPECTATIONS VALIDATION ──────────────────────────────────────
def task_ge_validation(**ctx):
    from ge_validation import run_ge_validation
    result = run_ge_validation(DATA_PATH)
    ctx["ti"].xcom_push(key="ge_passed",  value=result["passed"])
    ctx["ti"].xcom_push(key="ge_failed",  value=result["failed"])
    ctx["ti"].xcom_push(key="ge_report",  value=result["report_path"])
    ctx["ti"].xcom_push(key="ge_success", value=result["success"])
    if not result["success"]:
        raise ValueError(
            f"Great Expectations validation FAILED — "
            f"{result['failed']} expectation(s) not met: "
            f"{result['failed_expectations']}"
        )
    log.info(
        "GE validation passed: %d/%d expectations met. Report: %s",
        result["passed"], result["evaluated"], result["report_path"],
    )

# ── 3. PRE-PROCESSING + MODEL DEVELOPMENT ───────────────────────────────────
def task_train_model(**ctx):
    import joblib, pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from imblearn.over_sampling import SMOTE

    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["Country","City"]).copy()
    df["AQI Class"] = df["AQI Category"].apply(
        lambda c: "Good" if c=="Good" else ("Moderate" if c=="Moderate" else "Unhealthy"))
    df["total_pollution"]    = df["CO AQI Value"]+df["Ozone AQI Value"]+df["NO2 AQI Value"]+df["PM2.5 AQI Value"]
    df["pm25_ozone_ratio"]   = df["PM2.5 AQI Value"]/(df["Ozone AQI Value"]+1)
    df["co_no2_interaction"] = df["CO AQI Value"]*df["NO2 AQI Value"]

    X = df[FEATURES]
    le = LabelEncoder()
    y  = le.fit_transform(df["AQI Class"])
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    Xr,yr = SMOTE(random_state=42).fit_resample(Xtr,y_train)

    candidates = {
        "Logistic Regression": LogisticRegression(C=0.05,max_iter=1000,random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100,max_depth=4,
                                                      min_samples_leaf=20,random_state=42,n_jobs=-1),
    }
    best_name,best_model,best_f1 = None,None,-1.0
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    results = {}

    for name,m in candidates.items():
        cvs = cross_val_score(m,Xr,yr,cv=cv,scoring="f1_weighted")
        m.fit(Xr,yr)
        preds = m.predict(Xte)
        acc   = accuracy_score(y_test,preds)
        f1    = f1_score(y_test,preds,average="weighted")
        results[name] = {"acc": acc, "f1": f1, "cv": cvs.mean()}
        log.info("%s Acc=%.4f F1=%.4f",name,acc,f1)
        if f1 > best_f1:
            best_f1,best_model,best_name = f1,m,name

    joblib.dump(best_model, f"{MODELS_DIR}/aqi_model.pkl")
    joblib.dump(scaler,     f"{MODELS_DIR}/aqi_scaler.pkl")
    joblib.dump(le,         f"{MODELS_DIR}/aqi_label_encoder.pkl")
    ref = X_train.copy(); ref["target"] = y_train
    ref.to_csv(f"{MODELS_DIR}/training_reference.csv", index=False)

    # Save the 20% test split for drift comparison (real train vs test distributions)
    test_ref = X_test.copy(); test_ref["target"] = y_test
    test_ref.to_csv(f"{MODELS_DIR}/current_data.csv", index=False)
    df.to_csv(f"{MODELS_DIR}/clean_dataset.csv", index=False)

    log.info("Model files saved. Best: %s F1=%.4f", best_name, best_f1)

    try:
        import mlflow, mlflow.sklearn
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI","http://mlflow:5000"))
        mlflow.set_experiment("AQI_Classification_CMP6230")
        for name, m in candidates.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_param("model", name)
                mlflow.log_metric("accuracy",    results[name]["acc"])
                mlflow.log_metric("f1_weighted", results[name]["f1"])
                mlflow.log_metric("cv_f1_mean",  results[name]["cv"])
        log.info("MLflow logging complete.")
    except Exception as e:
        log.warning("MLflow logging failed (non-fatal): %s", e)

    ctx["ti"].xcom_push(key="best_f1", value=best_f1)
    ctx["ti"].xcom_push(key="best_model", value=best_name)

# ── 4. EVALUATE ──────────────────────────────────────────────────────────
def task_evaluate_model(**ctx):
    import joblib, pandas as pd
    from sklearn.metrics import classification_report, accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    model  = joblib.load(f"{MODELS_DIR}/aqi_model.pkl")
    scaler = joblib.load(f"{MODELS_DIR}/aqi_scaler.pkl")
    le     = joblib.load(f"{MODELS_DIR}/aqi_label_encoder.pkl")
    df = pd.read_csv(DATA_PATH).dropna(subset=["Country","City"]).copy()
    df["AQI Class"] = df["AQI Category"].apply(
        lambda c: "Good" if c=="Good" else ("Moderate" if c=="Moderate" else "Unhealthy"))
    df["total_pollution"]    = df["CO AQI Value"]+df["Ozone AQI Value"]+df["NO2 AQI Value"]+df["PM2.5 AQI Value"]
    df["pm25_ozone_ratio"]   = df["PM2.5 AQI Value"]/(df["Ozone AQI Value"]+1)
    df["co_no2_interaction"] = df["CO AQI Value"]*df["NO2 AQI Value"]
    le2 = LabelEncoder(); y = le2.fit_transform(df["AQI Class"])
    _,Xte,_,yte = train_test_split(df[FEATURES],y,test_size=0.2,random_state=42,stratify=y)
    preds = model.predict(scaler.transform(Xte))
    acc = accuracy_score(yte,preds); f1 = f1_score(yte,preds,average="weighted")
    log.info("Eval Acc=%.4f F1=%.4f", acc, f1)
    log.info("\n%s", classification_report(yte,preds,target_names=list(le.classes_)))

# ── 5. MODEL DEPLOYMENT ──────────────────────────────────────────────────
def task_load_to_warehouse(**ctx):
    import pandas as pd
    from db_writer import write_aqi_records
    clean_path = f"{MODELS_DIR}/clean_dataset.csv"
    if not Path(clean_path).exists():
        log.warning("No clean_dataset.csv found, skipping warehouse load")
        return
    df = pd.read_csv(clean_path)
    sample = df.sample(n=min(500, len(df)), random_state=42)
    try:
        inserted = write_aqi_records(sample)
        log.info("Loaded %d rows into MariaDB warehouse", inserted)
    except Exception as e:
        log.warning("Warehouse load failed (non-fatal): %s", e)

# ── 6. MODEL MONITORING ──────────────────────────────────────────────────
def task_drift_check(**ctx):
    import pandas as pd
    from psi_drift import psi_report
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset

    os.makedirs(REPORTS_DIR, exist_ok=True)
    ref_path = f"{MODELS_DIR}/training_reference.csv"
    cur_path = f"{MODELS_DIR}/current_data.csv"
    if not Path(ref_path).exists():
        log.warning("No reference data, skipping drift")
        return

    ref  = pd.read_csv(ref_path)
    if Path(cur_path).exists():
        cur = pd.read_csv(cur_path)
        log.info("Using held-out test set (current_data.csv) as current distribution")
    else:
        cur = ref.sample(frac=0.3, random_state=99)
        log.info("current_data.csv not found - falling back to bootstrapped sample of reference")
    cols = [c for c in FEATURES if c in ref.columns]

    psi = psi_report(ref, cur, cols)
    log.info("PSI report: %s", psi)

    ts0 = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    evidently_report = Report(metrics=[DataDriftPreset()])
    evidently_report.run(reference_data=ref[cols], current_data=cur[cols])
    evidently_path = f"{REPORTS_DIR}/aqi_drift_report_{ts0}.html"
    Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    evidently_report.save_html(evidently_path)
    log.info("Evidently drift report saved to %s", evidently_path)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    html_path = f"{REPORTS_DIR}/psi_report_{ts}.html"
    def _level(val):
        if val < 0.1:   return ("green",  "No Drift")
        elif val < 0.25: return ("orange", "Moderate")
        else:            return ("red",    "Significant")

    rows_html = ""
    for feat, val in psi["per_feature_psi"].items():
        color, label = _level(val)
        rows_html += "<tr><td>" + feat + "</td><td>" + str(val) + "</td>"
        rows_html += "<td style='color:" + color + "'>" + label + "</td></tr>"

    html_content = f"""
    <html><head><title>PSI Drift Report — {ts}</title>
    <style>
      body {{ font-family: Arial, sans-serif; margin: 40px; background:#f5f8ff; }}
      h1 {{ color:#1F3864; }}
      table {{ border-collapse: collapse; width: 100%; max-width:700px; }}
      th, td {{ border:1px solid #ccc; padding:10px; text-align:left; }}
      th {{ background:#2E75B6; color:white; }}
      .summary {{ font-size:18px; margin-bottom:20px; padding:15px; border-radius:6px;
                  background:{'#d4edda' if psi['status']=='no_drift' else ('#fff3cd' if psi['status']=='moderate_drift' else '#f8d7da')}; }}
    </style></head><body>
      <h1>PSI Drift Monitoring Report</h1>
      <p>Generated: {datetime.utcnow().isoformat()} UTC</p>
      <div class="summary"><b>Overall Status:</b> {psi['status'].replace('_',' ').title()}
        &nbsp;|&nbsp; <b>Max PSI:</b> {psi['max_psi']}</div>
      <table>
        <tr><th>Feature</th><th>PSI Value</th><th>Drift Level</th></tr>
        {rows_html}
      </table>
      <p style="margin-top:20px;color:#666;font-size:13px;">
        PSI &lt; 0.1 = No drift &nbsp;|&nbsp; 0.1&ndash;0.25 = Moderate drift &nbsp;|&nbsp; &gt; 0.25 = Significant drift
      </p>
    </body></html>
    """
    with open(html_path, "w") as f:
        f.write(html_content)
    log.info("PSI HTML report saved to %s", html_path)

    Path(os.path.dirname(DRIFT_LOG)).mkdir(parents=True, exist_ok=True)
    with open(DRIFT_LOG,"a") as f:
        f.write(json.dumps({
            "timestamp":   datetime.utcnow().isoformat(),
            "psi_max":     psi["max_psi"],
            "psi_status":  psi["status"],
            "psi_per_feature": psi["per_feature_psi"],
        })+"\n")
    log.info("Monitoring complete. PSI max=%.4f (%s)", psi["max_psi"], psi["status"])

with DAG(
    dag_id="aqi_pipeline",
    description="AQI MLOps Pipeline — CMP6230 Bidhan K.C",
    default_args=default_args,
    schedule="0 2 * * *",
    start_date=datetime(2025,1,1),
    catchup=False,
    tags=["mlops","aqi","cmp6230"],
) as dag:
    t1 = PythonOperator(task_id="data_ingestion",    python_callable=task_data_ingestion)
    t2 = PythonOperator(task_id="ge_validation",     python_callable=task_ge_validation,
                        execution_timeout=timedelta(minutes=10))
    t3 = PythonOperator(task_id="model_development", python_callable=task_train_model,
                        execution_timeout=timedelta(minutes=30))
    t4 = PythonOperator(task_id="evaluate_model",    python_callable=task_evaluate_model)
    t5 = PythonOperator(task_id="model_deployment",  python_callable=task_load_to_warehouse,
                        execution_timeout=timedelta(minutes=10))
    t6 = PythonOperator(task_id="model_monitoring",  python_callable=task_drift_check)

    t1 >> t2 >> t3 >> t4 >> t5 >> t6
