"""Code from notebook 04, in cell order."""
from importlib import import_module
_cell = import_module("src.01_preprocessing")._cell

@_cell
def initialize_tuning_results():
    global results_df_optimize
    results_df_optimize = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])

@_cell
def configure_cross_validation():
    global cv
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

@_cell
def build_forest_search_pipeline():
    global rf_pipeline
    rf_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))])

@_cell
def configure_forest_grid():
    global param_grid_rf
    param_grid_rf = {'model__n_estimators': [50, 100, 200, 300], 'model__max_depth': [5, 10, 15, None], 'model__min_samples_split': [2, 5, 10, 15, 20], 'model__min_samples_leaf': [1, 2, 4, 6, 8, 10]}

@_cell
def configure_f1_scorer():
    global f1_yes
    f1_yes = make_scorer(f1_score, pos_label='Yes')

@_cell
def build_forest_grid_search():
    global grid_rf
    grid_rf = GridSearchCV(estimator=rf_pipeline, param_grid=param_grid_rf, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

@_cell
def run_forest_grid_search():
    return grid_rf.fit(X_train, y_train)

@_cell
def show_forest_best_params():
    print('Best parameters:')
    return print(grid_rf.best_params_)

@_cell
def predict_optimized_forest():
    global best_rf, y_pred_rf_opt, y_proba_rf_opt
    best_rf = grid_rf.best_estimator_
    y_pred_rf_opt = best_rf.predict(X_test)
    y_proba_rf_opt = best_rf.predict_proba(X_test)[:, 1]

@_cell
def score_optimized_forest():
    results_df_optimize.loc[len(results_df_optimize)] = ['Random Forest', precision_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_rf_opt) * 100]

@_cell
def configure_svm_grid():
    global param_grid_svm
    param_grid_svm = {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1, 1], 'model__kernel': ['linear', 'poly', 'rbf', 'sigmoid', 'precomputed']}

@_cell
def build_svm_grid_search():
    global grid_svm
    grid_svm = GridSearchCV(estimator=svm_pipeline, param_grid=param_grid_svm, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

@_cell
def run_svm_grid_search():
    return grid_svm.fit(X2_train, y2_train)

@_cell
def show_svm_best_params():
    print('Best parameters:')
    return print(grid_svm.best_params_)

@_cell
def predict_optimized_svm():
    global best_svm, y_pred_svm_opt, y_proba_svm_opt
    best_svm = grid_svm.best_estimator_
    y_pred_svm_opt = best_svm.predict(X2_test)
    y_proba_svm_opt = best_svm.predict_proba(X2_test)[:, 1]

@_cell
def score_optimized_svm():
    results_df_optimize.loc[len(results_df_optimize)] = ['SVM', precision_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, recall_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, f1_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y_proba_svm_opt) * 100]

@_cell
def build_logistic_search_pipeline():
    global logreg_pipeline
    logreg_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))])

@_cell
def configure_logistic_grid():
    global param_grid_logreg
    param_grid_logreg = {'model__C': [0.01, 0.1, 1, 10, 100], 'model__solver': ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga'], 'model__penalty': ['l1', 'l2', 'elasticnet']}

@_cell
def build_logistic_grid_search():
    global grid_logreg
    grid_logreg = GridSearchCV(estimator=logreg_pipeline, param_grid=param_grid_logreg, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)

@_cell
def run_logistic_grid_search():
    return grid_logreg.fit(X_train, y_train)

@_cell
def show_logistic_best_params():
    print('Best parameters:')
    return print(grid_logreg.best_params_)

@_cell
def predict_optimized_logistic():
    global best_logreg, y_pred_logreg_opt, y_proba_logreg_opt
    best_logreg = grid_logreg.best_estimator_
    y_pred_logreg_opt = best_logreg.predict(X_test)
    y_proba_logreg_opt = best_logreg.predict_proba(X_test)[:, 1]

@_cell
def score_optimized_logistic():
    results_df_optimize.loc[len(results_df_optimize)] = ['Logistic Regression', precision_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_logreg_opt) * 100]

@_cell
def show_baseline_results():
    return results_df

@_cell
def show_optimized_results():
    return results_df_optimize

def optimize_churn_models():
    """Run this notebook stage in the shared session."""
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
