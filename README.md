# Customer Analysis

Customer preparation, segmentation and churn modeling, organized into four stages. The original notebook and its saved results have been preserved in four notebooks and a separate output archive.

## Layout

| Location | Purpose |
| --- | --- |
| `app/` | Streamlit dashboard for viewing saved results |
| `data/raw/` | Original customer CSV |
| `data/processed/` | Prepared and generated segmented data |
| `outputs/notebook/` | Archived notebook outputs, with a cell-to-file manifest |
| `outputs/runs/` | Results and plots produced by future pipeline runs |
| `dag/` | Airflow workflow |
| `model/` | Generated model artifacts |
| `notebooks/` | Original cells and saved outputs, split into four stages |
| `src/` | Reusable pipeline functions and the cell-by-cell reference |

## Pipeline

1. `src.preprocessing.preprocess_customers` explores and cleans the data, creates features and saves plots.
2. `src.segmentation.segment_customers` compares clustering methods, assigns three K-Means segments and saves profiles and plots.
3. `src.modeling.train_churn_models` compares five classifiers with and without the cluster feature and saves baseline pipelines.
4. `src.tuning.optimize_churn_models` tunes Random Forest, SVM and Logistic Regression on the baseline features.

Each stage has helper functions and a final stage function used by the DAG. `src/notebook_cells.py` also preserves each original code cell as a callable function, with stage wrappers and shared module state. It is a reference to the historical workflow. The DAG uses the refactored modules, which save artifacts and avoid the notebook's shared state.

The notebooks preserve the historical cell order, code and outputs. They depend on variables and imports from earlier stages. The CSV paths were updated for the new layout. Historical notebook results were extracted without rerunning cells. The manifest in `outputs/notebook/manifest.json` maps original zero-based cell numbers to the saved files. Large search logs are retained as text.

The notebook chose Logistic Regression for continued analysis. The pipeline keeps all baseline comparison models and tuned models. The cluster-feature comparison is exploratory because clustering is fitted on the full dataset, including the test portion.

## Local environment

Use Python 3.12 or 3.13. A local virtual environment has been created in `.venv`. Install dependencies when the package index is reachable.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints/airflow-3.13.txt -r requirements-airflow.txt
```

The example uses Python 3.13. For Python 3.12, use `constraints/airflow-3.12.txt`. The constraints are the Airflow 3.1.0 release files.

For the dashboard and pipeline libraries without Airflow, install `requirements.txt` instead. Notebook tools can be installed separately with `python -m pip install -r requirements-notebook.txt`. Keeping notebook tools separate avoids adding them to the container images.

## Optional execution

The following commands are provided for future use. The project and notebook cells were not executed during the reorganization.

```bash
streamlit run app/streamlit_app.py
```

For local Airflow, set `AIRFLOW_HOME` to a writable directory and `AIRFLOW__CORE__DAGS_FOLDER` to the absolute path of `dag/`, then run `airflow standalone`. Trigger the `customer_analysis` DAG manually. The DAG has no automatic schedule. Grid searches can take substantial time and memory.

## Containers

```bash
HOST_UID="$(id -u)" docker compose up --build
```

The dashboard is available on port 8501 and Airflow on port 8080. Airflow standalone prints its login information in the container logs. Compose mounts the local data, outputs and model directories so generated artifacts persist. The dashboard mounts data and outputs read-only. The container user needs write access to those directories for pipeline runs.

## Data handling

Customer CSVs and historical notebook outputs can contain customer-level information. Review repository visibility and access before sharing. Generated run outputs, model binaries and the virtual environment are ignored by Git. The existing raw and prepared CSVs and archived notebook outputs are tracked.
