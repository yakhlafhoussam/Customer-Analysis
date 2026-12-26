"""Code from notebook 01, in cell order."""
from pathlib import Path
import os
ROOT = Path(os.environ.get('CUSTOMER_ANALYSIS_ROOT', Path(__file__).resolve().parents[1])).resolve()
RAW_DATA = ROOT / 'data/raw/data.csv'
CLEAN_DATA = ROOT / 'data/processed/clean_data.csv'
from functools import wraps
from types import SimpleNamespace
DATA_PATH = str(RAW_DATA)
_state = SimpleNamespace()

def _cell(function):

    @wraps(function)
    def run():
        namespace = function.__globals__
        namespace.update(vars(_state))
        try:
            return function()
        finally:
            for name in function.__code__.co_names:
                if name in namespace and (not name.startswith('_')):
                    setattr(_state, name, namespace[name])
    return run

@_cell
def import_libraries():
    global AgglomerativeClustering, ColumnTransformer, DBSCAN, DecisionTreeClassifier, GridSearchCV, KMeans, LogisticRegression, OneHotEncoder, PCA, Pipeline, RandomForestClassifier, SVC, SimpleImputer, StandardScaler, StratifiedKFold, XGBClassifier, calinski_harabasz_score, classification_report, confusion_matrix, davies_bouldin_score, f1_score, make_scorer, pd, plt, precision_score, recall_score, roc_auc_score, silhouette_score, sns, train_test_split
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    from sklearn.model_selection import StratifiedKFold, GridSearchCV

@_cell
def load_data():
    global DATA_PATH, df_raw
    df_raw = pd.read_csv(DATA_PATH)
    return print(f'Dataset shape: {df_raw.shape}')

@_cell
def show_column_types():
    print('===== TYPES DES COLONNES =====')
    return print(df_raw.dtypes)

@_cell
def list_columns():
    return df_raw.columns.tolist()

@_cell
def describe_data():
    return df_raw.describe()

@_cell
def show_category_frequencies():
    global col
    print('===== FREQUENCES =====')
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']:
        print(f'\n--- {col} ---')
        print(df_raw[col].value_counts())

@_cell
def convert_total_charges():
    df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce')
    return df_raw['TotalCharges'].dtype

@_cell
def show_missing_values():
    print('\n===== VALEURS MANQUANTES =====')
    return print(df_raw.isnull().sum())

@_cell
def inspect_missing_charges():
    global df_clean
    df_clean = df_raw.copy()
    return df_clean[df_clean['TotalCharges'].isna()].head(10)

@_cell
def fill_missing_charges():
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)

@_cell
def create_service_feature():
    global services
    services = ['PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    df_clean['total_service'] = (df_clean[services] == 'Yes').sum(axis=1)
    return df_clean.head(10)

@_cell
def create_tenure_feature():
    global bins, labels
    bins = [-1, 12, 36, 60, 72]
    labels = ['Short_Term', 'Mid_Term', 'Long_Term', 'Very_Long_Term']
    df_clean['client_type'] = pd.cut(df_clean['tenure'], bins=bins, labels=labels)
    return df_clean.head(10)

@_cell
def plot_charge_boxplots():
    global col, columns
    columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in columns:
        plt.figure(figsize=(10, 4))
        plt.boxplot(df_clean[col], vert=False)
        plt.xlabel(col)
        plt.title(f'Boxplot de {col}')
        plt.show()

@_cell
def save_clean_data_and_encode_binary():
    global X, binary_cols, col
    df_clean.to_csv(str(CLEAN_DATA), index=False)
    X = df_clean.copy()
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        X[col] = X[col].map({'No': 0, 'Yes': 1, 'Female': 0, 'Male': 1})

@_cell
def encode_contract():
    X['Contract'] = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})

@_cell
def encode_categories():
    global X, cat_cols
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaymentMethod', 'client_type']
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)

@_cell
def scale_features():
    global X_scaled, num_scale, scaler
    X_scaled = X.copy()
    num_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X_scaled[num_scale] = scaler.fit_transform(X_scaled[num_scale])
    return X_scaled.head(10)

def preprocess_customers():
    """Run this notebook stage in the shared session."""
    import_libraries()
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
