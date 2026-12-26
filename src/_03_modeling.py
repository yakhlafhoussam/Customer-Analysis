"""Code from notebook 03, in cell order."""
from src._01_preprocessing import ROOT, save_table, save_plot, save_stage_state, load_stage_state
from src import _01_preprocessing as preprocessing
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

OUTPUT_DIR = ROOT / "outputs" / "03_modeling"


def prepare_baseline_features():
    global X, y
    X = df_clean.drop(columns=['customerID', 'Churn', 'Cluster'])
    y = df_clean['Churn']

def show_churn_distribution():
    print(save_table(y.value_counts(), OUTPUT_DIR, "churn_counts"))
    return print(save_table(y.value_counts(normalize=True).mul(100).round(2), OUTPUT_DIR, "churn_percentage"))

def split_baseline_data():
    global X_test, X_train, y_test, y_train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def identify_baseline_features():
    global categorical_features, numeric_features
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', numeric_features)
    return print('Categorical:', categorical_features)

def build_baseline_pipelines():
    global categorical_pipeline, numeric_pipeline
    numeric_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])

def build_baseline_preprocessor():
    global preprocessor
    preprocessor = ColumnTransformer([('num', numeric_pipeline, numeric_features), ('cat', categorical_pipeline, categorical_features)])

def initialize_model_results():
    global models, results_df
    results_df = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    models = []

def define_confusion_matrix_plot():
    global plot_all_confusion_matrices

    def plot_all_confusion_matrices(models, name):
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()
        for i, model in enumerate(models):
            cm = confusion_matrix(model['y_true'], model['y_pred'], labels=['No', 'Yes'])
            sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
            axes[i].set_title(f"Confusion Matrix - {model['name']}")
        fig.delaxes(axes[5])
        plt.tight_layout()
        save_plot(OUTPUT_DIR, name)
        plt.show()

def build_logistic_pipeline():
    global logistic_pipeline
    logistic_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])

def fit_logistic_model():
    logistic_pipeline.fit(X_train, y_train)
    return logistic_pipeline.predict(X_test)

def predict_logistic():
    global y_pred, y_proba
    y_pred = logistic_pipeline.predict(X_test)
    y_proba = logistic_pipeline.predict_proba(X_test)[:, 1]

def score_logistic():
    results_df.loc[len(results_df)] = ['Logistic Regression', precision_score(y_test, y_pred, pos_label='Yes') * 100, recall_score(y_test, y_pred, pos_label='Yes') * 100, f1_score(y_test, y_pred, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba) * 100]
    save_table(results_df, OUTPUT_DIR, "score_logistic")

def record_logistic_predictions():
    return models.append({'name': 'Logistic Regression', 'y_true': y_test, 'y_pred': y_pred})

def build_tree_pipeline():
    global decision_tree_pipeline
    decision_tree_pipeline = Pipeline([('preprocessor', preprocessor), ('model', DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])

def fit_tree_model():
    global y_pred_dt, y_proba_dt
    decision_tree_pipeline.fit(X_train, y_train)
    y_pred_dt = decision_tree_pipeline.predict(X_test)
    y_proba_dt = decision_tree_pipeline.predict_proba(X_test)[:, 1]

def score_tree():
    results_df.loc[len(results_df)] = ['Decision Tree', precision_score(y_test, y_pred_dt, pos_label='Yes') * 100, recall_score(y_test, y_pred_dt, pos_label='Yes') * 100, f1_score(y_test, y_pred_dt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_dt) * 100]
    save_table(results_df, OUTPUT_DIR, "score_tree")

def record_tree_predictions():
    return models.append({'name': 'Decision Tree', 'y_true': y_test, 'y_pred': y_pred_dt})

def build_forest_pipeline():
    global random_forest_pipeline
    random_forest_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])

def fit_forest_model():
    global y_pred_rf, y_proba_rf
    random_forest_pipeline.fit(X_train, y_train)
    y_pred_rf = random_forest_pipeline.predict(X_test)
    y_proba_rf = random_forest_pipeline.predict_proba(X_test)[:, 1]

def score_forest():
    results_df.loc[len(results_df)] = ['Random Forest', precision_score(y_test, y_pred_rf, pos_label='Yes') * 100, recall_score(y_test, y_pred_rf, pos_label='Yes') * 100, f1_score(y_test, y_pred_rf, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_rf) * 100]
    save_table(results_df, OUTPUT_DIR, "score_forest")

def record_forest_predictions():
    return models.append({'name': 'Random Forest', 'y_true': y_test, 'y_pred': y_pred_rf})

def build_svm_pipeline():
    global svm_pipeline
    svm_pipeline = Pipeline([('preprocessor', preprocessor), ('model', SVC(class_weight='balanced', probability=True, random_state=42))])

def fit_svm_model():
    global y_pred_svm, y_proba_svm
    svm_pipeline.fit(X_train, y_train)
    y_pred_svm = svm_pipeline.predict(X_test)
    y_proba_svm = svm_pipeline.predict_proba(X_test)[:, 1]

def score_svm():
    results_df.loc[len(results_df)] = ['SVM', precision_score(y_test, y_pred_svm, pos_label='Yes') * 100, recall_score(y_test, y_pred_svm, pos_label='Yes') * 100, f1_score(y_test, y_pred_svm, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_svm) * 100]
    save_table(results_df, OUTPUT_DIR, "score_svm")

def record_svm_predictions():
    return models.append({'name': 'SVM', 'y_true': y_test, 'y_pred': y_pred_svm})

def build_xgboost_pipeline():
    global xgb_pipeline
    xgb_pipeline = Pipeline([('preprocessor', preprocessor), ('model', XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])

def encode_xgboost_targets():
    global y_test_xgb, y_train_xgb
    y_train_xgb = y_train.map({'No': 0, 'Yes': 1})
    y_test_xgb = y_test.map({'No': 0, 'Yes': 1})

def fit_xgboost_model():
    global y_pred_xgb, y_proba_xgb
    xgb_pipeline.fit(X_train, y_train_xgb)
    y_pred_xgb = xgb_pipeline.predict(X_test)
    y_proba_xgb = xgb_pipeline.predict_proba(X_test)[:, 1]

def score_xgboost():
    results_df.loc[len(results_df)] = ['XGBoost', precision_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, recall_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, f1_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, roc_auc_score(y_test_xgb, y_proba_xgb) * 100]
    save_table(results_df, OUTPUT_DIR, "score_xgboost")

def record_xgboost_predictions():
    global y_pred_xgb_labels, y_test_xgb_labels
    y_pred_xgb_labels = pd.Series(y_pred_xgb).map({0: 'No', 1: 'Yes'})
    y_test_xgb_labels = pd.Series(y_test_xgb).map({0: 'No', 1: 'Yes'})
    return models.append({'name': 'XGBoost', 'y_true': y_test_xgb_labels, 'y_pred': y_pred_xgb_labels})

def show_baseline_scores():
    return save_table(results_df, OUTPUT_DIR, "show_baseline_scores")

def plot_baseline_confusion_matrices():
    return plot_all_confusion_matrices(models, "baseline_confusion_matrices")

def prepare_cluster_features():
    global X2, y2
    X2 = df_clean.drop(columns=['customerID', 'Churn'])
    y2 = df_clean['Churn']
    return X2['Cluster'].dtype

def split_cluster_data():
    global X2_test, X2_train, y2_test, y2_train
    X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42, stratify=y2)

def identify_cluster_features():
    global categorical_features, numeric_features
    numeric_features = X2_train.select_dtypes(include=['int64', 'int32', 'float64']).columns.tolist()
    categorical_features = X2_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', numeric_features)
    return print('Categorical:', categorical_features)

def build_cluster_pipelines():
    global categorical_pipeline, numeric_pipeline
    numeric_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])

def build_cluster_preprocessor():
    global preprocessor_Cluster
    preprocessor_Cluster = ColumnTransformer([('num', numeric_pipeline, numeric_features), ('cat', categorical_pipeline, categorical_features)])

def initialize_cluster_results():
    global models, results_df_Cluster
    results_df_Cluster = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    models = []

def build_cluster_logistic():
    global logistic_pipeline
    logistic_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])

def fit_cluster_logistic():
    logistic_pipeline.fit(X2_train, y2_train)
    return logistic_pipeline.predict(X2_test)

def predict_cluster_logistic():
    global y2_pred, y2_proba
    y2_pred = logistic_pipeline.predict(X2_test)
    y2_proba = logistic_pipeline.predict_proba(X2_test)[:, 1]

def score_cluster_logistic():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Logistic Regression', precision_score(y2_test, y2_pred, pos_label='Yes') * 100, recall_score(y2_test, y2_pred, pos_label='Yes') * 100, f1_score(y2_test, y2_pred, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba) * 100]
    save_table(results_df_Cluster, OUTPUT_DIR, "score_cluster_logistic")

def record_cluster_logistic():
    return models.append({'name': 'Logistic Regression', 'y_true': y2_test, 'y_pred': y2_pred})

def build_cluster_tree():
    global decision_tree_pipeline
    decision_tree_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])

def fit_cluster_tree():
    global y2_pred_dt, y2_proba_dt
    decision_tree_pipeline.fit(X2_train, y2_train)
    y2_pred_dt = decision_tree_pipeline.predict(X2_test)
    y2_proba_dt = decision_tree_pipeline.predict_proba(X2_test)[:, 1]

def score_cluster_tree():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Decision Tree', precision_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_dt) * 100]
    save_table(results_df_Cluster, OUTPUT_DIR, "score_cluster_tree")

def record_cluster_tree():
    return models.append({'name': 'Decision Tree', 'y_true': y2_test, 'y_pred': y2_pred_dt})

def build_cluster_forest():
    global random_forest_pipeline
    random_forest_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])

def fit_cluster_forest():
    global y2_pred_rf, y2_proba_rf
    random_forest_pipeline.fit(X2_train, y2_train)
    y2_pred_rf = random_forest_pipeline.predict(X2_test)
    y2_proba_rf = random_forest_pipeline.predict_proba(X2_test)[:, 1]

def score_cluster_forest():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Random Forest', precision_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_rf) * 100]
    save_table(results_df_Cluster, OUTPUT_DIR, "score_cluster_forest")

def record_cluster_forest():
    return models.append({'name': 'Random Forest', 'y_true': y2_test, 'y_pred': y2_pred_rf})

def build_cluster_svm():
    global svm_pipeline
    svm_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', SVC(class_weight='balanced', probability=True, random_state=42))])

def fit_cluster_svm():
    global y2_pred_svm, y2_proba_svm
    svm_pipeline.fit(X2_train, y2_train)
    y2_pred_svm = svm_pipeline.predict(X2_test)
    y2_proba_svm = svm_pipeline.predict_proba(X2_test)[:, 1]

def score_cluster_svm():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['SVM', precision_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_svm) * 100]
    save_table(results_df_Cluster, OUTPUT_DIR, "score_cluster_svm")

def record_cluster_svm():
    return models.append({'name': 'SVM', 'y_true': y2_test, 'y_pred': y2_pred_svm})

def build_cluster_xgboost():
    global xgb_pipeline
    xgb_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])

def encode_cluster_xgboost_targets():
    global y2_test_xgb, y2_train_xgb
    y2_train_xgb = y2_train.map({'No': 0, 'Yes': 1})
    y2_test_xgb = y2_test.map({'No': 0, 'Yes': 1})

def fit_cluster_xgboost():
    global y2_pred_xgb, y2_proba_xgb
    xgb_pipeline.fit(X2_train, y2_train_xgb)
    y2_pred_xgb = xgb_pipeline.predict(X2_test)
    y2_proba_xgb = xgb_pipeline.predict_proba(X2_test)[:, 1]

def score_cluster_xgboost():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['XGBoost', precision_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, recall_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, f1_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, roc_auc_score(y2_test_xgb, y2_proba_xgb) * 100]
    save_table(results_df_Cluster, OUTPUT_DIR, "score_cluster_xgboost")

def record_cluster_xgboost():
    global y2_pred_xgb_labels, y2_test_xgb_labels
    y2_pred_xgb_labels = pd.Series(y2_pred_xgb).map({0: 'No', 1: 'Yes'})
    y2_test_xgb_labels = pd.Series(y2_test_xgb).map({0: 'No', 1: 'Yes'})
    return models.append({'name': 'XGBoost', 'y_true': y2_test_xgb_labels, 'y_pred': y2_pred_xgb_labels})

def show_baseline_comparison():
    return save_table(results_df, OUTPUT_DIR, "show_baseline_comparison")

def show_cluster_scores():
    return save_table(results_df_Cluster, OUTPUT_DIR, "show_cluster_scores")

def plot_cluster_confusion_matrices():
    return plot_all_confusion_matrices(models, "cluster_confusion_matrices")

def setup_modeling():
    global df_clean
    df_clean = preprocessing.df_clean

def train_churn_models(persist_state=False):
    """Run this notebook stage in the shared session."""
    if persist_state:
        vars(preprocessing).update(load_stage_state("segmentation"))
    setup_modeling()
    prepare_baseline_features()
    show_churn_distribution()
    split_baseline_data()
    identify_baseline_features()
    build_baseline_pipelines()
    build_baseline_preprocessor()
    initialize_model_results()
    define_confusion_matrix_plot()
    build_logistic_pipeline()
    fit_logistic_model()
    predict_logistic()
    score_logistic()
    record_logistic_predictions()
    build_tree_pipeline()
    fit_tree_model()
    score_tree()
    record_tree_predictions()
    build_forest_pipeline()
    fit_forest_model()
    score_forest()
    record_forest_predictions()
    build_svm_pipeline()
    fit_svm_model()
    score_svm()
    record_svm_predictions()
    build_xgboost_pipeline()
    encode_xgboost_targets()
    fit_xgboost_model()
    score_xgboost()
    record_xgboost_predictions()
    show_baseline_scores()
    plot_baseline_confusion_matrices()
    prepare_cluster_features()
    split_cluster_data()
    identify_cluster_features()
    build_cluster_pipelines()
    build_cluster_preprocessor()
    initialize_cluster_results()
    build_cluster_logistic()
    fit_cluster_logistic()
    predict_cluster_logistic()
    score_cluster_logistic()
    record_cluster_logistic()
    build_cluster_tree()
    fit_cluster_tree()
    score_cluster_tree()
    record_cluster_tree()
    build_cluster_forest()
    fit_cluster_forest()
    score_cluster_forest()
    record_cluster_forest()
    build_cluster_svm()
    fit_cluster_svm()
    score_cluster_svm()
    record_cluster_svm()
    build_cluster_xgboost()
    encode_cluster_xgboost_targets()
    fit_cluster_xgboost()
    score_cluster_xgboost()
    record_cluster_xgboost()
    show_baseline_comparison()
    show_cluster_scores()
    plot_cluster_confusion_matrices()
    if persist_state:
        save_stage_state("modeling", {
            "X2_test": X2_test, "X2_train": X2_train,
            "X_test": X_test, "X_train": X_train,
            "y2_test": y2_test, "y2_train": y2_train,
            "y_test": y_test, "y_train": y_train,
            "preprocessor": preprocessor, "results_df": results_df,
            "svm_pipeline": svm_pipeline,
        })
