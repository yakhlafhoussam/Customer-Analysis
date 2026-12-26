"""Stage 1 — explore, clean and enrich customer records."""
import pandas as pd
import matplotlib.pyplot as plt

from src.config import RAW_DATA, CLEAN_DATA, RUN_OUTPUT
from src.io_utils import save_table, save_text, save_figure

CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "Churn",
]
SERVICES = [
    "PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]


def load_customers(path=RAW_DATA):
    return pd.read_csv(path)


def describe_customers(frame, output):
    save_text(f"Dataset shape: {frame.shape}\n{frame.dtypes}", output / "column_types.txt")
    save_table(frame.describe(include="all").T, output / "summary.csv", index=True)
    save_table(frame.isna().sum().rename("missing"), output / "missing_values.csv", index=True)
    save_text(frame.duplicated().sum(), output / "duplicate_count.txt")
    for column in CATEGORICAL:
        save_table(frame[column].value_counts(dropna=False).rename("count"),
                   output / f"frequency_{column}.csv", index=True)


def clean_charges(frame, output):
    clean = frame.copy()
    clean["TotalCharges"] = pd.to_numeric(clean["TotalCharges"], errors="coerce")
    missing = clean.loc[clean["TotalCharges"].isna()]
    save_table(missing, output / "missing_total_charges.csv")
    # The notebook fills missing charges for new customers with zero.
    if (missing["tenure"] != 0).any():
        raise ValueError("Missing TotalCharges found for customers with nonzero tenure.")
    clean["TotalCharges"] = clean["TotalCharges"].fillna(0)
    return clean


def engineer_features(frame):
    clean = frame.copy()
    clean["total_service"] = clean[SERVICES].eq("Yes").sum(axis=1)
    clean["client_type"] = pd.cut(
        clean["tenure"], bins=[-1, 12, 36, 60, 72],
        labels=["Short_Term", "Mid_Term", "Long_Term", "Very_Long_Term"],
    )
    return clean


def plot_charge_distributions(frame, output):
    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.boxplot(frame[column], vert=False)
        ax.set(xlabel=column, title=f"Distribution de {column}")
        save_figure(fig, output / f"boxplot_{column}.png")


def preprocess_customers(raw_path=RAW_DATA, clean_path=CLEAN_DATA, output=RUN_OUTPUT / "preprocessing"):
    """Run the preparation stage for the DAG."""
    raw = load_customers(raw_path)
    describe_customers(raw, output)
    clean = clean_charges(raw, output)
    clean = engineer_features(clean)
    plot_charge_distributions(clean, output)
    save_table(clean, clean_path)
    return str(clean_path)
