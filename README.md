# AQI Classification MLOps Pipeline — CMP6230

**Author:** Bidhan K.C (25123789)

## How to Start the System

```bash
cd ~/MLOps
newgrp docker          # only needed if docker requires sudo
docker compose up -d
```

Wait ~60 seconds, then check everything is running:

```bash
docker compose ps
```

## How to Stop the System

```bash
cd ~/MLOps
docker compose down
```

(Data and trained models are preserved — only containers stop.)

---

## Service Links

| Service | URL | Username | Password |
|---|---|---|---|
| FastAPI (Swagger docs) | http://localhost:8000/docs | — | — |
| Airflow UI | http://localhost:8081 | airflow | airflow |
| MLflow UI | http://localhost:5000 | — | — |
| phpMyAdmin | http://localhost:8080 | admin | C0lumnStore! |

---

## Running the Pipeline (Airflow)

1. Open http://localhost:8081 and log in.
2. Find the `aqi_pipeline` DAG and unpause it (toggle on the left).
3. Click ▶ → **Trigger DAG**.
4. Open the DAG → **Graph** tab to watch the 6 stages run:
   - `data_ingestion` — validates the raw CSV exists with required columns
   - `ge_validation` — Great Expectations data quality suite (25 checks)
   - `model_development` — pre-processing, feature engineering, model training (Logistic Regression + Random Forest), MLflow logging
   - `evaluate_model` — reports accuracy/F1 on the held-out test set
   - `model_deployment` — loads cleaned data into the MariaDB star schema
   - `model_monitoring` — generates PSI and Evidently AI drift reports (train vs test)
5. Takes ~3–5 minutes. All green = success.

---

## Making Predictions (FastAPI)

**Via browser:**
- Open http://localhost:8000/docs
- Expand `POST /predict` → **Try it out**
- Enter values and click **Execute**

**Via terminal:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"co_aqi": 4, "ozone_aqi": 30, "no2_aqi": 10, "pm25_aqi": 20}'
```

---

## Viewing Data Quality Reports (Great Expectations)

After `ge_validation` runs, an HTML data quality report is saved in:

```
~/MLOps/monitoring/reports/ge_report_*.html
```

Open the latest one directly:

```bash
ls -t ~/MLOps/monitoring/reports/ge_report_*.html | head -1 | xargs xdg-open
```

This shows all 25 expectations (column existence, null checks, value ranges, category validation, row/column counts) with pass/fail status.

---

## Viewing Drift Monitoring Reports

After `model_monitoring` runs, drift reports are saved in:

```
~/MLOps/monitoring/reports/
```

Open the latest Evidently AI report:

```bash
ls -t ~/MLOps/monitoring/reports/aqi_drift_report_*.html | head -1 | xargs xdg-open
```

Open the latest PSI report:

```bash
ls -t ~/MLOps/monitoring/reports/psi_report_*.html | head -1 | xargs xdg-open
```

Full drift history log:

```bash
cat ~/MLOps/monitoring/drift_log.jsonl
```

---

## Viewing the Database (phpMyAdmin)

1. Open http://localhost:8080
2. Log in with `admin` / `C0lumnStore!`
3. Select database `aqi_datawarehouse`
4. Tables: `fact_air_quality`, `dim_location`, `dim_country`, `dim_aqi_category`

---

## Viewing Experiments (MLflow)

1. Open http://localhost:5000
2. Click experiment `AQI_Classification_CMP6230`
3. Compare runs for Logistic Regression and Random Forest (accuracy, F1, CV score)

---

## Project Structure

```
MLOps/
├── airflow/
│   ├── dags/
│   │   ├── aqi_pipeline_dag.py   # main DAG (6-stage pipeline)
│   │   ├── ge_validation.py      # Great Expectations data quality suite
│   │   ├── db_writer.py          # writes records to MariaDB star schema
│   │   └── psi_drift.py          # PSI drift calculation
│   └── Dockerfile
├── data/
│   └── global_air_pollution_dataset.csv
├── db/
│   └── init.sql                  # star schema DDL (fact + dimension tables)
├── fastapi/
│   ├── main.py                   # prediction API
│   └── models/                   # trained model artefacts (.pkl) + reference data
├── mlflow/
│   └── artifacts/
├── monitoring/
│   ├── drift_log.jsonl
│   └── reports/                  # Great Expectations + Evidently + PSI HTML reports
└── docker-compose.yml
```
