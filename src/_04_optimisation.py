"""Code from notebook 04, in cell order."""
from src._01_preprocessing import ROOT, save_table, load_stage_state
from src import _03_modeling as modeling
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, make_scorer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV

OUTPUT_DIR = ROOT / "outputs" / "04_optimisation"


def initialize_tuning_results():
    global results_df_optimize
    results_df_optimize = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])

def configure_cross_validation():
    global cv
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def build_forest_search_pipeline():
    global rf_pipeline
    rf_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))])

def configure_forest_grid():
    global param_grid_rf
    param_grid_rf = {'model__n_estimators': [50, 100, 200, 300], 'model__max_depth': [5, 10, 15, None], 'model__min_samples_split': [2, 5, 10, 15, 20], 'model__min_samples_leaf': [1, 2, 4, 6, 8, 10]}

def configure_f1_scorer():
    global f1_yes
    f1_yes = make_scorer(f1_score, pos_label='Yes')

def build_forest_grid_search():
    global grid_rf
    grid_rf = GridSearchCV(estimator=rf_pipeline, param_grid=param_grid_rf, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

def run_forest_grid_search():
    return grid_rf.fit(X_train, y_train)

def show_forest_best_params():
    print('Best parameters:')
    return print(grid_rf.best_params_)

def predict_optimized_forest():
    global best_rf, y_pred_rf_opt, y_proba_rf_opt
    best_rf = grid_rf.best_estimator_
    y_pred_rf_opt = best_rf.predict(X_test)
    y_proba_rf_opt = best_rf.predict_proba(X_test)[:, 1]

def score_optimized_forest():
    results_df_optimize.loc[len(results_df_optimize)] = ['Random Forest', precision_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_rf_opt) * 100]
    save_table(results_df_optimize, OUTPUT_DIR, "score_optimized_forest")

def build_svm_search_pipeline():
    global svm_pipeline
    svm_pipeline = Pipeline([("preprocessor", preprocessor), ("model", SVC(class_weight="balanced", probability=True, random_state=42))])


def configure_svm_grid():
    global param_grid_svm
    param_grid_svm = {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1, 1], 'model__kernel': ['linear', 'poly', 'rbf', 'sigmoid']}

def build_svm_grid_search():
    global grid_svm
    grid_svm = GridSearchCV(estimator=svm_pipeline, param_grid=param_grid_svm, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

def run_svm_grid_search():
    return grid_svm.fit(X_train, y_train)

def show_svm_best_params():
    print('Best parameters:')
    return print(grid_svm.best_params_)

def predict_optimized_svm():
    global best_svm, y_pred_svm_opt, y_proba_svm_opt
    best_svm = grid_svm.best_estimator_
    y_pred_svm_opt = best_svm.predict(X_test)
    y_proba_svm_opt = best_svm.predict_proba(X_test)[:, 1]

def score_optimized_svm():
    results_df_optimize.loc[len(results_df_optimize)] = ['SVM', precision_score(y_test, y_pred_svm_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_svm_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_svm_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_svm_opt) * 100]
    save_table(results_df_optimize, OUTPUT_DIR, "score_optimized_svm")

def build_logistic_search_pipeline():
    global logreg_pipeline
    logreg_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))])

def configure_logistic_grid():
    global param_grid_logreg
    param_grid_logreg = [
        {"model__C": [0.01, 0.1, 1, 10, 100], "model__solver": ["lbfgs", "newton-cg", "newton-cholesky", "sag"], "model__penalty": ["l2"]},
        {"model__C": [0.01, 0.1, 1, 10, 100], "model__solver": ["liblinear", "saga"], "model__penalty": ["l1", "l2"]},
        {"model__C": [0.01, 0.1, 1, 10, 100], "model__solver": ["saga"], "model__penalty": ["elasticnet"], "model__l1_ratio": [0.25, 0.5, 0.75]},
    ]


def build_logistic_grid_search():
    global grid_logreg
    grid_logreg = GridSearchCV(estimator=logreg_pipeline, param_grid=param_grid_logreg, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

def run_logistic_grid_search():
    return grid_logreg.fit(X_train, y_train)

def show_logistic_best_params():
    print('Best parameters:')
    return print(grid_logreg.best_params_)

def predict_optimized_logistic():
    global best_logreg, y_pred_logreg_opt, y_proba_logreg_opt
    best_logreg = grid_logreg.best_estimator_
    y_pred_logreg_opt = best_logreg.predict(X_test)
    y_proba_logreg_opt = best_logreg.predict_proba(X_test)[:, 1]

def score_optimized_logistic():
    results_df_optimize.loc[len(results_df_optimize)] = ['Logistic Regression', precision_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_logreg_opt) * 100]
    save_table(results_df_optimize, OUTPUT_DIR, "score_optimized_logistic")

def show_baseline_results():
    return save_table(results_df, OUTPUT_DIR, "show_baseline_results")

def show_optimized_results():
    return save_table(results_df_optimize, OUTPUT_DIR, "show_optimized_results")

def save_best_model():
    best_row = results_df_optimize.loc[results_df_optimize["F1-score"].idxmax()]
    fitted_models = {
        "Random Forest": best_rf,
        "SVM": best_svm,
        "Logistic Regression": best_logreg,
    }
    best_model = fitted_models[best_row["Model"]]
    model_path = ROOT / "model" / "best_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"Saved {best_row['Model']} with F1-score {best_row['F1-score']:.2f}% to {model_path}")
    return model_path


def setup_optimisation():
    global X2_test, X2_train, X_test, X_train, preprocessor, results_df, svm_pipeline, y2_test, y2_train, y_test, y_train
    X2_test = modeling.X2_test
    X2_train = modeling.X2_train
    X_test = modeling.X_test
    X_train = modeling.X_train
    preprocessor = modeling.preprocessor
    results_df = modeling.results_df
    svm_pipeline = modeling.svm_pipeline
    y2_test = modeling.y2_test
    y2_train = modeling.y2_train
    y_test = modeling.y_test
    y_train = modeling.y_train

def optimize_churn_models(persist_state=False):
    """Run this notebook stage in the shared session."""
    if persist_state:
        vars(modeling).update(load_stage_state("modeling"))
    setup_optimisation()
    initialize_tuning_results()
    configure_cross_validation()
    build_forest_search_pipeline()
    configure_forest_grid()
    configure_f1_scorer()
    build_forest_grid_search()
    run_forest_grid_search()
    show_forest_best_params()
    predict_optimized_forest()
    score_optimized_forest()
    build_svm_search_pipeline()
    configure_svm_grid()
    build_svm_grid_search()
    run_svm_grid_search()
    show_svm_best_params()
    predict_optimized_svm()
    score_optimized_svm()
    build_logistic_search_pipeline()
    configure_logistic_grid()
    build_logistic_grid_search()
    run_logistic_grid_search()
    show_logistic_best_params()
    predict_optimized_logistic()
    score_optimized_logistic()
    show_baseline_results()
    show_optimized_results()
    save_best_model()
