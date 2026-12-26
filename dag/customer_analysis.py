"""Run the four customer analysis stages in order."""
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("CUSTOMER_ANALYSIS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator
from src._01_preprocessing import preprocess_customers
from src._02_segmentation import segment_customers
from src._03_modeling import train_churn_models
from src._04_optimisation import optimize_churn_models



with DAG(
    dag_id="customer_analysis",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    description="Run the four customer analysis notebooks in order",
) as dag:
    prepare = PythonOperator(
        task_id="preprocess_customers",
        python_callable=preprocess_customers,
        op_kwargs={"persist_state": True}, do_xcom_push=False,
    )
    segment = PythonOperator(
        task_id="segment_customers",
        python_callable=segment_customers,
        op_kwargs={"persist_state": True}, do_xcom_push=False,
    )
    train = PythonOperator(
        task_id="train_churn_models",
        python_callable=train_churn_models,
        op_kwargs={"persist_state": True}, do_xcom_push=False,
    )
    tune = PythonOperator(
        task_id="optimize_churn_models",
        python_callable=optimize_churn_models,
        op_kwargs={"persist_state": True}, do_xcom_push=False,
    )
    prepare >> segment >> train >> tune
