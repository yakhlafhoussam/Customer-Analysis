# Customer Analysis

Customer preparation, segmentation and churn modeling, organized into four stages. The original notebook and its saved results have been preserved in four notebooks and a separate output archive.

## Layout

| Location | Purpose |
| --- | --- |
| `app/` | Streamlit dashboard for viewing saved results |
| `data/raw/` | Original customer CSV |
| `data/processed/` | Prepared and generated segmented data |
| `outputs/notebook/` | Archived notebook outputs, with a cell-to-file manifest |
| `outputs/01_preprocessing/` through `outputs/04_optimisation/` | CSV tables and PNG plots saved by each stage |
| `outputs/runs/` | Reserved for generated run outputs |
| `dag/` | Airflow workflow |
| `model/` | Generated model artifacts |
| `notebooks/` | Original cells and saved outputs, split into four stages |
| `src/` | Reusable pipeline functions and the cell-by-cell reference |

## Pipeline

1. `src/_01_preprocessing.py · preprocess_customers` explores and cleans the data, creates features and displays plots.
2. `src/_02_segmentation.py · segment_customers` compares clustering methods, assigns three K-Means segments and displays profiles and plots.
3. `src/_03_modeling.py · train_churn_models` compares five classifiers with and without the cluster feature.
4. `src/_04_optimisation.py · optimize_churn_models` tunes Random Forest, SVM and Logistic Regression on the baseline features.

Each file in `src/` corresponds to one notebook. Each code cell has a descriptive function name, such as `load_data`. The last function in each module calls its cell functions in order.

The stages share notebook variables through a common session. The DAG calls the four stage functions directly in separate tasks. It saves the required state under `outputs/runs/state/` for the next task. Workers need access to the same output directory. Start with preparation and follow the notebook order when calling stages directly.

The notebooks call the matching functions in `src/` in cell order. Run the stages in order in the same kernel because later stages use variables from earlier stages. Saved outputs are from the original notebook execution. The manifest in `outputs/notebook/manifest.json` maps original zero-based cell numbers to the saved files. Large search logs are retained as text.

The notebook chose Logistic Regression for continued analysis. The notebook functions retain the fitted models in the shared session. The cluster-feature comparison is exploratory because clustering is fitted on the full dataset, including the test portion.

## Local environment

Use Python 3.12 or 3.13. The project uses a single requirements file for all components.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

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

The dashboard is available on port 8501 and Airflow on port 8080. Use **Predict churn** in the dashboard after the optimisation stage has saved `model/best_model.joblib`. The form applies the training feature calculations and displays the prediction and churn probability. Airflow standalone prints its login information in the container logs. Compose mounts the local data, outputs and model directories so generated artifacts persist. The dashboard mounts data and outputs read-only. The container user needs write access to those directories for pipeline runs.

## Data handling

Customer CSVs and historical notebook outputs can contain customer-level information. Review repository visibility and access before sharing. Generated run outputs, model binaries and the virtual environment are ignored by Git. The existing raw and prepared CSVs and archived notebook outputs are tracked.

Each stage saves displayed tables as CSV and plots as PNG in its matching output folder. Files with the same name are replaced on the next run. Generated outputs are ignored by Git.
