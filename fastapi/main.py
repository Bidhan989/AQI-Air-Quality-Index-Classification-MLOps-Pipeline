"""
main.py — AQI FastAPI Service | CMP6230 Bidhan K.C
Endpoints:
  GET  /            health check
  POST /predict     single prediction
  GET  /drift/report  latest Evidently HTML report
  POST /drift/run   trigger drift check
"""
import os, json, logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

MODELS_DIR  = os.environ.get("MODELS_DIR",  "/app/models")
REPORTS_DIR = os.environ.get("REPORTS_DIR", "/app/monitoring/reports")
DRIFT_LOG   = os.environ.get("DRIFT_LOG",   "/app/monitoring/drift_log.jsonl")
Path(REPORTS_DIR).mkdir(parents=True, exist_ok=True)

FEATURES = [
    "total_pollution", "pm25_ozone_ratio", "co_no2_interaction",
    "CO AQI Value", "Ozone AQI Value", "NO2 AQI Value", "PM2.5 AQI Value",
]

def load_artefacts():
    paths = [os.path.join(MODELS_DIR, f)
             for f in ["aqi_model.pkl","aqi_scaler.pkl","aqi_label_encoder.pkl"]]
    if not all(Path(p).exists() for p in paths):
        log.warning("Model files not found — train first")
        return None, None, None
    return (joblib.load(paths[0]), joblib.load(paths[1]), joblib.load(paths[2]))

model, scaler, le = load_artefacts()

app = FastAPI(title="AQI Classification API",
              description="CMP6230 MLOps Pipeline — Bidhan K.C", version="1.0.0")

class PollutantInput(BaseModel):
    co_aqi:    float = Field(..., ge=0, example=4)
    ozone_aqi: float = Field(..., ge=0, example=30)
    no2_aqi:   float = Field(..., ge=0, example=10)
    pm25_aqi:  float = Field(..., ge=0, example=20)

class PredictionResponse(BaseModel):
    prediction:    str
    confidence:    Optional[float] = None
    probabilities: Optional[dict]  = None
    timestamp:     str

def build_features(co, ozone, no2, pm25):
    return pd.DataFrame([[
        co+ozone+no2+pm25,
        pm25/(ozone+1),
        co*no2,
        co, ozone, no2, pm25
    ]], columns=FEATURES)

@app.get("/")
def root():
    return {"service": "AQI API", "status": "ok" if model else "degraded", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PollutantInput):
    global model, scaler, le
    if model is None:
        model, scaler, le = load_artefacts()
    if model is None:
        raise HTTPException(503, "Model not loaded — run training DAG first")
    X    = build_features(payload.co_aqi, payload.ozone_aqi, payload.no2_aqi, payload.pm25_aqi)
    X_sc = scaler.transform(X)
    pred = le.inverse_transform(model.predict(X_sc))[0]
    proba, conf = None, None
    if hasattr(model, "predict_proba"):
        arr   = model.predict_proba(X_sc)[0]
        conf  = float(arr.max())
        proba = {c: round(float(p),4) for c,p in zip(le.classes_, arr)}
    return PredictionResponse(prediction=pred, confidence=conf,
                              probabilities=proba,
                              timestamp=datetime.utcnow().isoformat())

@app.post("/drift/run")
def run_drift():
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
    except ImportError:
        raise HTTPException(500, "evidently not installed")
    ref_path = os.path.join(MODELS_DIR, "training_reference.csv")
    cur_path = os.path.join(MODELS_DIR, "current_data.csv")
    if not Path(ref_path).exists():
        raise HTTPException(404, "No reference data — train first")
    reference = pd.read_csv(ref_path)
    current   = pd.read_csv(cur_path) if Path(cur_path).exists() \
                else reference.sample(frac=0.3, random_state=99)
    num_cols  = [c for c in FEATURES if c in reference.columns]
    report    = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference[num_cols], current_data=current[num_cols])
    ts       = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    html_out = os.path.join(REPORTS_DIR, f"drift_{ts}.html")
    report.save_html(html_out)
    result       = report.as_dict()
    drift        = result["metrics"][0]["result"].get("dataset_drift", False)
    drift_share  = result["metrics"][0]["result"].get("share_of_drifted_columns", 0)
    entry = {"timestamp": datetime.utcnow().isoformat(),
             "dataset_drift": drift, "drift_share": drift_share, "report": html_out}
    with open(DRIFT_LOG, "a") as f:
        f.write(json.dumps(entry)+"\n")
    return {"dataset_drift": drift, "drift_share": drift_share, "report": html_out}

@app.get("/drift/report", response_class=HTMLResponse)
def drift_report():
    reports = sorted(Path(REPORTS_DIR).glob("drift_*.html"))
    if not reports:
        return HTMLResponse("<h2>No drift reports yet — POST /drift/run first</h2>")
    return HTMLResponse(open(reports[-1]).read())

@app.get("/drift/history")
def drift_history():
    if not Path(DRIFT_LOG).exists():
        return {"history": []}
    return {"history": [json.loads(l) for l in open(DRIFT_LOG) if l.strip()]}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
