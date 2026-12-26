"""Read saved customer analysis results without retraining models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from importlib import import_module

preparation = import_module("src.01_preprocessing")
PROJECT_ROOT = preparation.ROOT
CLEAN_DATA = preparation.CLEAN_DATA

CLUSTERED_DATA = PROJECT_ROOT / "data/processed/clustered_data.csv"
RUN_OUTPUT = PROJECT_ROOT / "outputs/runs"

st.set_page_config(page_title="Customer Analysis", layout="wide")
st.title("Customer Analysis")
section = st.sidebar.radio("View", ["Customer data", "Segmentation", "Model comparison", "Notebook plots"])

if section == "Customer data":
    if CLEAN_DATA.exists():
        data = pd.read_csv(CLEAN_DATA)
        st.metric("Customers", len(data))
        st.dataframe(data.head(100), use_container_width=True)
    else:
        st.info("Prepared data is not available yet.")
elif section == "Segmentation":
    if CLUSTERED_DATA.exists():
        data = pd.read_csv(CLUSTERED_DATA)
        st.bar_chart(data["Cluster"].value_counts().sort_index())
    else:
        st.info("Clustered data is not available yet.")
    plot = RUN_OUTPUT / "segmentation/kmeans_pca.png"
    if plot.exists():
        st.image(str(plot))
elif section == "Model comparison":
    for label, path in [
        ("Baseline", RUN_OUTPUT / "modeling/baseline/model_scores.csv"),
        ("With cluster", RUN_OUTPUT / "modeling/with_cluster/model_scores.csv"),
        ("Tuned", RUN_OUTPUT / "tuning/optimized_model_scores.csv"),
    ]:
        st.subheader(label)
        if path.exists():
            st.dataframe(pd.read_csv(path), use_container_width=True)
        else:
            st.info("No pipeline output saved for this view.")
    saved = PROJECT_ROOT / "outputs/notebook/cell_130_optimized_model_scores_00.md"
    if saved.exists():
        st.subheader("Saved notebook tuning results")
        st.code(saved.read_text())
else:
    plots = sorted((PROJECT_ROOT / "outputs/notebook").glob("*.png"))
    if plots:
        selected = st.selectbox("Saved plot", plots, format_func=lambda p: p.stem)
        st.image(str(selected))
    else:
        st.info("No saved notebook plots.")
