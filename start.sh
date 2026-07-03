#!/bin/bash
cd ~/MLOps
echo "Starting all containers..."
docker compose up -d

echo "Waiting for Airflow to be ready..."
sleep 45

echo "Triggering aqi_pipeline DAG..."
docker exec cmp5366_airflow_scheduler airflow dags unpause aqi_pipeline
docker exec cmp5366_airflow_scheduler airflow dags trigger aqi_pipeline

echo ""
echo "✅ System started and DAG triggered!"
echo "  Airflow:  http://localhost:8081  (watch the run in Graph view)"
echo "  FastAPI:  http://localhost:8000/docs"
echo "  MLflow:   http://localhost:5000"
echo "  phpMyAdmin: http://localhost:8080"
