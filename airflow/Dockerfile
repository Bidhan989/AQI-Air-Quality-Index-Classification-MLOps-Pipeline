FROM apache/airflow:2.9.1-python3.11
USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
USER airflow
RUN pip install --no-cache-dir \
    scikit-learn==1.4.2 \
    imbalanced-learn==0.12.2 \
    pandas==2.2.2 \
    numpy==1.26.4 \
    joblib==1.4.2 \
    mlflow==2.13.0 \
    evidently==0.4.30 \
    great-expectations==0.18.19 \
    requests==2.32.3 \
    pymysql==1.1.0
