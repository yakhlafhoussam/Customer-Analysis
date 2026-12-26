"""Code from notebook 01, in cell order."""
from pathlib import Path
from types import SimpleNamespace
import os

ROOT = Path(os.environ.get("CUSTOMER_ANALYSIS_ROOT", Path(__file__).resolve().parents[1])).resolve()
RAW_DATA = ROOT / "data/raw/data.csv"
CLEAN_DATA = ROOT / "data/processed/clean_data.csv"
_state = SimpleNamespace()


def cell_001():
    import pandas as pd
    _state.pd = pd
    import matplotlib.pyplot as plt
    _state.plt = plt
    import seaborn as sns
    _state.sns = sns
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    _state.StandardScaler = StandardScaler
    _state.OneHotEncoder = OneHotEncoder
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    _state.KMeans = KMeans
    _state.AgglomerativeClustering = AgglomerativeClustering
    _state.DBSCAN = DBSCAN
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    _state.silhouette_score = silhouette_score
    _state.davies_bouldin_score = davies_bouldin_score
    _state.calinski_harabasz_score = calinski_harabasz_score
    from sklearn.decomposition import PCA
    _state.PCA = PCA
    from sklearn.model_selection import train_test_split
    _state.train_test_split = train_test_split
    from sklearn.pipeline import Pipeline
    _state.Pipeline = Pipeline
    from sklearn.impute import SimpleImputer
    _state.SimpleImputer = SimpleImputer
    from sklearn.compose import ColumnTransformer
    _state.ColumnTransformer = ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    _state.LogisticRegression = LogisticRegression
    from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer
    _state.classification_report = classification_report
    _state.precision_score = precision_score
    _state.recall_score = recall_score
    _state.f1_score = f1_score
    _state.roc_auc_score = roc_auc_score
    _state.confusion_matrix = confusion_matrix
    _state.make_scorer = make_scorer
    from sklearn.tree import DecisionTreeClassifier
    _state.DecisionTreeClassifier = DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    _state.RandomForestClassifier = RandomForestClassifier
    from sklearn.svm import SVC
    _state.SVC = SVC
    from xgboost import XGBClassifier
    _state.XGBClassifier = XGBClassifier
    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    _state.StratifiedKFold = StratifiedKFold
    _state.GridSearchCV = GridSearchCV

def cell_002():
    _state.DATA_PATH = str(RAW_DATA)
    _state.df_raw = _state.pd.read_csv(_state.DATA_PATH)
    return print(f'Dataset shape: {_state.df_raw.shape}')

def cell_003():
    print('===== TYPES DES COLONNES =====')
    return print(_state.df_raw.dtypes)

def cell_004():
    return _state.df_raw.columns.tolist()

def cell_005():
    return _state.df_raw.describe()

def cell_006():
    print('===== FREQUENCES =====')
    for _state.col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']:
        print(f'\n--- {_state.col} ---')
        print(_state.df_raw[_state.col].value_counts())

def cell_007():
    _state.df_raw['TotalCharges'] = _state.pd.to_numeric(_state.df_raw['TotalCharges'], errors='coerce')
    return _state.df_raw['TotalCharges'].dtype

def cell_008():
    print('\n===== VALEURS MANQUANTES =====')
    return print(_state.df_raw.isnull().sum())

def cell_009():
    _state.df_clean = _state.df_raw.copy()
    return _state.df_clean[_state.df_clean['TotalCharges'].isna()].head(10)

def cell_011():
    _state.df_clean['TotalCharges'] = _state.df_clean['TotalCharges'].fillna(0)

def cell_012():
    _state.services = ['PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    _state.df_clean['total_service'] = (_state.df_clean[_state.services] == 'Yes').sum(axis=1)
    return _state.df_clean.head(10)

def cell_013():
    _state.bins = [-1, 12, 36, 60, 72]
    _state.labels = ['Short_Term', 'Mid_Term', 'Long_Term', 'Very_Long_Term']
    _state.df_clean['client_type'] = _state.pd.cut(_state.df_clean['tenure'], bins=_state.bins, labels=_state.labels)
    return _state.df_clean.head(10)

def cell_014():
    _state.columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for _state.col in _state.columns:
        _state.plt.figure(figsize=(10, 4))
        _state.plt.boxplot(_state.df_clean[_state.col], vert=False)
        _state.plt.xlabel(_state.col)
        _state.plt.title(f'Boxplot de {_state.col}')
        _state.plt.show()

def cell_015():
    _state.df_clean.to_csv(str(CLEAN_DATA), index=False)
    _state.X = _state.df_clean.copy()
    _state.binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for _state.col in _state.binary_cols:
        _state.X[_state.col] = _state.X[_state.col].map({'No': 0, 'Yes': 1, 'Female': 0, 'Male': 1})

def cell_016():
    _state.X['Contract'] = _state.X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})

def cell_017():
    _state.cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaymentMethod', 'client_type']
    _state.X = _state.pd.get_dummies(_state.X, columns=_state.cat_cols, dtype=int)

def cell_018():
    _state.X_scaled = _state.X.copy()
    _state.num_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
    _state.scaler = _state.StandardScaler()
    _state.X_scaled[_state.num_scale] = _state.scaler.fit_transform(_state.X_scaled[_state.num_scale])
    return _state.X_scaled.head(10)


def preprocess_customers():
    """Run this notebook stage in the shared session."""
    cell_001()
    cell_002()
    cell_003()
    cell_004()
    cell_005()
    cell_006()
    cell_007()
    cell_008()
    cell_009()
    cell_011()
    cell_012()
    cell_013()
    cell_014()
    cell_015()
    cell_016()
    cell_017()
    cell_018()
