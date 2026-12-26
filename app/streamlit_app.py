"""Read saved customer analysis results without retraining models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from src._01_preprocessing import ROOT as PROJECT_ROOT, CLEAN_DATA

CLUSTERED_DATA = PROJECT_ROOT / "data/processed/clustered_data.csv"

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
    plot = PROJECT_ROOT / "outputs/02_segmentation/plot_cluster_pca.png"
    if plot.exists():
        st.image(str(plot))
elif section == "Model comparison":
    for label, path in [
        ("Baseline", PROJECT_ROOT / "outputs/03_modeling/show_baseline_scores.csv"),
        ("With cluster", PROJECT_ROOT / "outputs/03_modeling/show_cluster_scores.csv"),
        ("Tuned", PROJECT_ROOT / "outputs/04_optimisation/show_optimized_results.csv"),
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
