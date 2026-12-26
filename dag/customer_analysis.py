"""Airflow DAG for the four customer analysis stages."""
import os
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(os.environ.get("CUSTOMER_ANALYSIS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from src.preprocessing import preprocess_customers
from src.segmentation import segment_customers
from src.modeling import train_churn_models
from src.tuning import optimize_churn_models

with DAG(
    dag_id="customer_analysis",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    description="Prepare, segment, compare and tune customer churn models",
) as dag:
    prepare = PythonOperator(task_id="preprocess_customers", python_callable=preprocess_customers)
    segment = PythonOperator(task_id="segment_customers", python_callable=segment_customers)
    train = PythonOperator(task_id="train_churn_models", python_callable=train_churn_models)
    tune = PythonOperator(task_id="optimize_churn_models", python_callable=optimize_churn_models)
    prepare >> segment >> train >> tune
