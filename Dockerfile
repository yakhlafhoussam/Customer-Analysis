FROM python:3.12-slim AS base
ENV PYTHONPATH=/opt/customer-analysis PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg CUSTOMER_ANALYSIS_ROOT=/opt/customer-analysis
WORKDIR /opt/customer-analysis
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements.txt
COPY constraints ./constraints
RUN pip install --no-cache-dir -c constraints/airflow-3.12.txt -r requirements.txt
COPY src ./src
COPY app ./app
COPY dag ./dag

FROM base AS dashboard
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]

FROM base AS airflow
COPY requirements-airflow.txt requirements-airflow.txt
RUN pip install --no-cache-dir -c constraints/airflow-3.12.txt -r requirements-airflow.txt
ENV AIRFLOW_HOME=/opt/airflow AIRFLOW__CORE__DAGS_FOLDER=/opt/customer-analysis/dag AIRFLOW__CORE__LOAD_EXAMPLES=False
RUN mkdir -p /opt/airflow && chmod 777 /opt/airflow
EXPOSE 8080
CMD ["airflow", "standalone"]
