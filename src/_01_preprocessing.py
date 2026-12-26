"""Code from notebook 01, in cell order."""
from pathlib import Path
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get('CUSTOMER_ANALYSIS_ROOT', Path(__file__).resolve().parents[1])).resolve()
RAW_DATA = ROOT / 'data/raw/data.csv'
CLEAN_DATA = ROOT / 'data/processed/clean_data.csv'
DATA_PATH = str(RAW_DATA)

def load_data():
    global DATA_PATH, df_raw
    df_raw = pd.read_csv(DATA_PATH)
    return print(f'Dataset shape: {df_raw.shape}')

def show_column_types():
    print('===== TYPES DES COLONNES =====')
    return print(df_raw.dtypes)

def list_columns():
    return df_raw.columns.tolist()

def describe_data():
    return df_raw.describe()

def show_category_frequencies():
    global col
    print('===== FREQUENCES =====')
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']:
        print(f'\n--- {col} ---')
        print(df_raw[col].value_counts())

def convert_total_charges():
    df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce')
    return df_raw['TotalCharges'].dtype

def show_missing_values():
    print('\n===== VALEURS MANQUANTES =====')
    return print(df_raw.isnull().sum())

def inspect_missing_charges():
    global df_clean
    df_clean = df_raw.copy()
    return df_clean[df_clean['TotalCharges'].isna()].head(10)

def fill_missing_charges():
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)

def create_service_feature():
    global services
    services = ['PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    df_clean['total_service'] = (df_clean[services] == 'Yes').sum(axis=1)
    return df_clean.head(10)

def create_tenure_feature():
    global bins, labels
    bins = [-1, 12, 36, 60, 72]
    labels = ['Short_Term', 'Mid_Term', 'Long_Term', 'Very_Long_Term']
    df_clean['client_type'] = pd.cut(df_clean['tenure'], bins=bins, labels=labels)
    return df_clean.head(10)

def plot_charge_boxplots():
    global col, columns
    columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in columns:
        plt.figure(figsize=(10, 4))
        plt.boxplot(df_clean[col], vert=False)
        plt.xlabel(col)
        plt.title(f'Boxplot de {col}')
        plt.show()

def save_clean_data_and_encode_binary():
    global X, binary_cols, col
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
    return X_scaled.head(10)

def preprocess_customers():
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
