"""Code from notebook 01, in cell order."""
from pathlib import Path
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get('CUSTOMER_ANALYSIS_ROOT', Path(__file__).resolve().parents[1])).resolve()
RAW_DATA = ROOT / 'data/raw/data.csv'
CLEAN_DATA = ROOT / 'data/processed/clean_data.csv'
DATA_PATH = str(RAW_DATA)

OUTPUT_DIR = ROOT / "outputs" / "01_preprocessing"


def save_table(value, directory, name):
    """Save a DataFrame or Series and return it for notebook display."""
    if isinstance(value, (pd.DataFrame, pd.Series)):
        directory.mkdir(parents=True, exist_ok=True)
        value.to_csv(directory / f"{name}.csv", index=True)
    return value


def save_plot(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    plt.gcf().savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")



STATE_DIR = ROOT / "outputs" / "runs" / "state"


def save_stage_state(stage, values):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(values, STATE_DIR / f"{stage}.joblib")


def load_stage_state(stage):
    return joblib.load(STATE_DIR / f"{stage}.joblib")


def load_data():
    global DATA_PATH, df_raw
    df_raw = pd.read_csv(DATA_PATH)
    return print(f'Dataset shape: {df_raw.shape}')

def show_column_types():
    print('===== TYPES DES COLONNES =====')
    return print(save_table(df_raw.dtypes, OUTPUT_DIR, "column_types"))

def list_columns():
    return df_raw.columns.tolist()

def describe_data():
    return save_table(df_raw.describe(), OUTPUT_DIR, "describe_data")

def show_category_frequencies():
    global col
    print('===== FREQUENCES =====')
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']:
        print(f'\n--- {col} ---')
        print(save_table(df_raw[col].value_counts(), OUTPUT_DIR, f"frequency_{col}"))

def convert_total_charges():
    df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce')
    return df_raw['TotalCharges'].dtype

def show_missing_values():
    print('\n===== VALEURS MANQUANTES =====')
    return print(save_table(df_raw.isnull().sum(), OUTPUT_DIR, "missing_values"))

def inspect_missing_charges():
    global df_clean
    df_clean = df_raw.copy()
    return save_table(df_clean[df_clean['TotalCharges'].isna()].head(10), OUTPUT_DIR, "inspect_missing_charges")

def fill_missing_charges():
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)

SERVICES = ["PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
TENURE_BINS = [-1, 12, 36, 60, 72]
TENURE_LABELS = ["Short_Term", "Mid_Term", "Long_Term", "Very_Long_Term"]


def add_service_feature(frame):
    frame["total_service"] = frame[SERVICES].eq("Yes").sum(axis=1)
    return frame


def add_tenure_feature(frame):
    frame["client_type"] = pd.cut(frame["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    return frame


def create_service_feature():
    global services
    services = SERVICES
    add_service_feature(df_clean)
    return save_table(df_clean.head(10), OUTPUT_DIR, "create_service_feature")


def create_tenure_feature():
    global bins, labels
    bins, labels = TENURE_BINS, TENURE_LABELS
    add_tenure_feature(df_clean)
    return save_table(df_clean.head(10), OUTPUT_DIR, "create_tenure_feature")


def prepare_prediction_features(frame):
    """Apply the same feature calculations used during training."""
    return add_tenure_feature(add_service_feature(frame.copy()))


def plot_charge_boxplots():
    global col, columns
    columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in columns:
        plt.figure(figsize=(10, 4))
        plt.boxplot(df_clean[col], vert=False)
        plt.xlabel(col)
        plt.title(f'Boxplot de {col}')
        save_plot(OUTPUT_DIR, f'boxplot_{col}')
        plt.show()

def save_clean_data_and_encode_binary():
    global X, binary_cols, col
    save_table(df_clean, OUTPUT_DIR, "cleaned_data")
    df_clean.to_csv(str(CLEAN_DATA), index=False)
    X = df_clean.copy()
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        X[col] = X[col].map({'No': 0, 'Yes': 1, 'Female': 0, 'Male': 1})

def encode_contract():
    X['Contract'] = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})

def encode_categories():
    global X, cat_cols
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaymentMethod', 'client_type']
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)

def scale_features():
    global X_scaled, num_scale, scaler
    X_scaled = X.copy()
    num_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X_scaled[num_scale] = scaler.fit_transform(X_scaled[num_scale])
    return save_table(X_scaled.head(10), OUTPUT_DIR, "scale_features")

def preprocess_customers(persist_state=False):
    """Run this notebook stage in the shared session."""
    load_data()
    show_column_types()
    list_columns()
    describe_data()
    show_category_frequencies()
    convert_total_charges()
    show_missing_values()
    inspect_missing_charges()
    fill_missing_charges()
    create_service_feature()
    create_tenure_feature()
    plot_charge_boxplots()
    save_clean_data_and_encode_binary()
    encode_contract()
    encode_categories()
    scale_features()
    if persist_state:
        save_stage_state("preprocessing", {"X_scaled": X_scaled, "df_clean": df_clean})
