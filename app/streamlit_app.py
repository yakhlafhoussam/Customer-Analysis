"""Read saved customer analysis results without retraining models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st
from src._01_preprocessing import ROOT as PROJECT_ROOT, CLEAN_DATA, prepare_prediction_features

CLUSTERED_DATA = PROJECT_ROOT / "data/processed/clustered_data.csv"

st.set_page_config(page_title="Customer Analysis", layout="wide")
st.title("Customer Analysis")
section = st.sidebar.radio("View", ["Customer data", "Segmentation", "Model comparison", "Predict churn", "Notebook plots"])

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
elif section == "Predict churn":
    st.subheader("Predict customer churn")
    model_path = PROJECT_ROOT / "model" / "best_model.joblib"
    if not model_path.exists():
        st.info("No saved model is available. Run the optimisation stage to create it.")
    else:
        @st.cache_resource
        def load_model(path, modified_time):
            return joblib.load(path)

        with st.form("churn_prediction"):
            left, right = st.columns(2)
            with left:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.number_input("Tenure in months", min_value=0, max_value=72, value=12, step=1)
                phone = st.selectbox("Phone service", ["Yes", "No"])
                multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            with right:
                service_options = ["No", "Yes", "No internet service"]
                security = st.selectbox("Online security", service_options)
                backup = st.selectbox("Online backup", service_options)
                protection = st.selectbox("Device protection", service_options)
                support = st.selectbox("Tech support", service_options)
                tv = st.selectbox("Streaming TV", service_options)
                movies = st.selectbox("Streaming movies", service_options)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless billing", ["Yes", "No"])
                payment = st.selectbox("Payment method", [
                    "Electronic check", "Mailed check", "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ])
                monthly = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=0.01)
                total = st.number_input("Total charges", min_value=0.0, value=840.0, step=0.01)
            submitted = st.form_submit_button("Predict churn")

        if submitted:
            customer = pd.DataFrame([{
                "gender": gender, "SeniorCitizen": senior, "Partner": partner,
                "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
                "MultipleLines": multiple, "InternetService": internet,
                "OnlineSecurity": security, "OnlineBackup": backup,
                "DeviceProtection": protection, "TechSupport": support,
                "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total,
            }])
            try:
                if phone == "No" and multiple != "No phone service":
                    raise ValueError("Select No phone service for multiple lines when phone service is No.")
                if phone == "Yes" and multiple == "No phone service":
                    raise ValueError("Select Yes or No for multiple lines when phone service is Yes.")
                internet_options = [security, backup, protection, support, tv, movies]
                if internet == "No" and any(value != "No internet service" for value in internet_options):
                    raise ValueError("Select No internet service for all internet add-ons.")
                if internet != "No" and "No internet service" in internet_options:
                    raise ValueError("Select Yes or No for internet add-ons when internet service is available.")
                model = load_model(str(model_path), model_path.stat().st_mtime_ns)
                features = prepare_prediction_features(customer)
                expected = list(model.feature_names_in_)
                if set(expected) != set(features.columns):
                    raise ValueError("The saved model expects a different set of features.")
                features = features[expected]
                prediction = model.predict(features)[0]
                probability = model.predict_proba(features)[0]
                classes = list(model.classes_)
                churn_class = "Yes" if "Yes" in classes else 1
                churn_probability = probability[classes.index(churn_class)]
                st.metric("Churn probability", f"{churn_probability:.1%}")
                st.write("Prediction", "Churn" if prediction in ("Yes", 1) else "No churn")
            except Exception as exc:
                st.error(f"Could not make a prediction: {exc}")
else:
    plots = sorted((PROJECT_ROOT / "outputs/notebook").glob("*.png"))
    if plots:
        selected = st.selectbox("Saved plot", plots, format_func=lambda p: p.stem)
        st.image(str(selected))
    else:
        st.info("No saved notebook plots.")
