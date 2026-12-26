"""Code from notebook 04, in cell order."""
from src.preprocessing import _state


def cell_104():
    _state.results_df_optimize = _state.pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])

def cell_105():
    _state.cv = _state.StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cell_106():
    _state.rf_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))])

def cell_107():
    _state.param_grid_rf = {'model__n_estimators': [50, 100, 200, 300], 'model__max_depth': [5, 10, 15, None], 'model__min_samples_split': [2, 5, 10, 15, 20], 'model__min_samples_leaf': [1, 2, 4, 6, 8, 10]}

def cell_108():
    _state.f1_yes = _state.make_scorer(_state.f1_score, pos_label='Yes')

def cell_109():
    _state.grid_rf = _state.GridSearchCV(estimator=_state.rf_pipeline, param_grid=_state.param_grid_rf, cv=_state.cv, scoring=_state.f1_yes, n_jobs=-1, verbose=1)

def cell_110():
    return _state.grid_rf.fit(_state.X_train, _state.y_train)

def cell_111():
    print('Best parameters:')
    return print(_state.grid_rf.best_params_)

def cell_112():
    _state.best_rf = _state.grid_rf.best_estimator_
    _state.y_pred_rf_opt = _state.best_rf.predict(_state.X_test)
    _state.y_proba_rf_opt = _state.best_rf.predict_proba(_state.X_test)[:, 1]

def cell_113():
    _state.results_df_optimize.loc[len(_state.results_df_optimize)] = ['Random Forest', _state.precision_score(_state.y_test, _state.y_pred_rf_opt, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred_rf_opt, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred_rf_opt, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba_rf_opt) * 100]

def cell_115():
    _state.param_grid_svm = {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1, 1], 'model__kernel': ['linear', 'poly', 'rbf', 'sigmoid', 'precomputed']}

def cell_116():
    _state.grid_svm = _state.GridSearchCV(estimator=_state.svm_pipeline, param_grid=_state.param_grid_svm, cv=_state.cv, scoring=_state.f1_yes, n_jobs=-1, verbose=1)

def cell_117():
    return _state.grid_svm.fit(_state.X2_train, _state.y2_train)

def cell_118():
    print('Best parameters:')
    return print(_state.grid_svm.best_params_)

def cell_119():
    _state.best_svm = _state.grid_svm.best_estimator_
    _state.y_pred_svm_opt = _state.best_svm.predict(_state.X2_test)
    _state.y_proba_svm_opt = _state.best_svm.predict_proba(_state.X2_test)[:, 1]

def cell_120():
    _state.results_df_optimize.loc[len(_state.results_df_optimize)] = ['SVM', _state.precision_score(_state.y2_test, _state.y_pred_svm_opt, pos_label='Yes') * 100, _state.recall_score(_state.y2_test, _state.y_pred_svm_opt, pos_label='Yes') * 100, _state.f1_score(_state.y2_test, _state.y_pred_svm_opt, pos_label='Yes') * 100, _state.roc_auc_score((_state.y2_test == 'Yes').astype(int), _state.y_proba_svm_opt) * 100]

def cell_122():
    _state.logreg_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))])

def cell_123():
    _state.param_grid_logreg = {'model__C': [0.01, 0.1, 1, 10, 100], 'model__solver': ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga'], 'model__penalty': ['l1', 'l2', 'elasticnet']}

def cell_124():
    _state.grid_logreg = _state.GridSearchCV(estimator=_state.logreg_pipeline, param_grid=_state.param_grid_logreg, cv=_state.cv, scoring=_state.f1_yes, n_jobs=-1, verbose=1)

def cell_125():
    return _state.grid_logreg.fit(_state.X_train, _state.y_train)

def cell_126():
    print('Best parameters:')
    return print(_state.grid_logreg.best_params_)

def cell_127():
    _state.best_logreg = _state.grid_logreg.best_estimator_
    _state.y_pred_logreg_opt = _state.best_logreg.predict(_state.X_test)
    _state.y_proba_logreg_opt = _state.best_logreg.predict_proba(_state.X_test)[:, 1]

def cell_128():
    _state.results_df_optimize.loc[len(_state.results_df_optimize)] = ['Logistic Regression', _state.precision_score(_state.y_test, _state.y_pred_logreg_opt, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred_logreg_opt, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred_logreg_opt, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba_logreg_opt) * 100]

def cell_129():
    return _state.results_df

def cell_130():
    return _state.results_df_optimize


def optimize_churn_models():
    """Run this notebook stage in the shared session."""
    cell_104()
    cell_105()
    cell_106()
    cell_107()
    cell_108()
    cell_109()
    cell_110()
    cell_111()
    cell_112()
    cell_113()
    cell_115()
    cell_116()
    cell_117()
    cell_118()
    cell_119()
    cell_120()
    cell_122()
    cell_123()
    cell_124()
    cell_125()
    cell_126()
    cell_127()
    cell_128()
    cell_129()
    cell_130()
