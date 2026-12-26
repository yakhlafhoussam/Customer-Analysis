"""Code from notebook 03, in cell order."""
from src.preprocessing import _state


def cell_037():
    _state.X = _state.df_clean.drop(columns=['customerID', 'Churn', 'Cluster'])
    _state.y = _state.df_clean['Churn']

def cell_038():
    print(_state.y.value_counts())
    return print(_state.y.value_counts(normalize=True).mul(100).round(2))

def cell_039():
    _state.X_train, _state.X_test, _state.y_train, _state.y_test = _state.train_test_split(_state.X, _state.y, test_size=0.2, random_state=42, stratify=_state.y)

def cell_040():
    _state.numeric_features = _state.X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    _state.categorical_features = _state.X_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', _state.numeric_features)
    return print('Categorical:', _state.categorical_features)

def cell_041():
    _state.numeric_pipeline = _state.Pipeline([('imputer', _state.SimpleImputer(strategy='median')), ('scaler', _state.StandardScaler())])
    _state.categorical_pipeline = _state.Pipeline([('imputer', _state.SimpleImputer(strategy='most_frequent')), ('encoder', _state.OneHotEncoder(handle_unknown='ignore'))])

def cell_042():
    _state.preprocessor = _state.ColumnTransformer([('num', _state.numeric_pipeline, _state.numeric_features), ('cat', _state.categorical_pipeline, _state.categorical_features)])

def cell_043():
    _state.results_df = _state.pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    _state.models = []

def cell_044():

    def plot_all_confusion_matrices(models):
        fig, axes = _state.plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()
        for i, model in enumerate(models):
            cm = _state.confusion_matrix(model['y_true'], model['y_pred'], labels=['No', 'Yes'])
            _state.sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
            axes[i].set_title(f"Confusion Matrix - {model['name']}")
        fig.delaxes(axes[5])
        _state.plt.tight_layout()
        _state.plt.show()
    _state.plot_all_confusion_matrices = plot_all_confusion_matrices

def cell_045():
    _state.logistic_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])

def cell_046():
    _state.logistic_pipeline.fit(_state.X_train, _state.y_train)
    return _state.logistic_pipeline.predict(_state.X_test)

def cell_047():
    _state.y_pred = _state.logistic_pipeline.predict(_state.X_test)
    _state.y_proba = _state.logistic_pipeline.predict_proba(_state.X_test)[:, 1]

def cell_048():
    _state.results_df.loc[len(_state.results_df)] = ['Logistic Regression', _state.precision_score(_state.y_test, _state.y_pred, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba) * 100]

def cell_049():
    return _state.models.append({'name': 'Logistic Regression', 'y_true': _state.y_test, 'y_pred': _state.y_pred})

def cell_051():
    _state.decision_tree_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])

def cell_052():
    _state.decision_tree_pipeline.fit(_state.X_train, _state.y_train)
    _state.y_pred_dt = _state.decision_tree_pipeline.predict(_state.X_test)
    _state.y_proba_dt = _state.decision_tree_pipeline.predict_proba(_state.X_test)[:, 1]

def cell_053():
    _state.results_df.loc[len(_state.results_df)] = ['Decision Tree', _state.precision_score(_state.y_test, _state.y_pred_dt, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred_dt, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred_dt, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba_dt) * 100]

def cell_054():
    return _state.models.append({'name': 'Decision Tree', 'y_true': _state.y_test, 'y_pred': _state.y_pred_dt})

def cell_056():
    _state.random_forest_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])

def cell_057():
    _state.random_forest_pipeline.fit(_state.X_train, _state.y_train)
    _state.y_pred_rf = _state.random_forest_pipeline.predict(_state.X_test)
    _state.y_proba_rf = _state.random_forest_pipeline.predict_proba(_state.X_test)[:, 1]

def cell_058():
    _state.results_df.loc[len(_state.results_df)] = ['Random Forest', _state.precision_score(_state.y_test, _state.y_pred_rf, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred_rf, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred_rf, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba_rf) * 100]

def cell_059():
    return _state.models.append({'name': 'Random Forest', 'y_true': _state.y_test, 'y_pred': _state.y_pred_rf})

def cell_060():
    _state.svm_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.SVC(class_weight='balanced', probability=True, random_state=42))])

def cell_061():
    _state.svm_pipeline.fit(_state.X_train, _state.y_train)
    _state.y_pred_svm = _state.svm_pipeline.predict(_state.X_test)
    _state.y_proba_svm = _state.svm_pipeline.predict_proba(_state.X_test)[:, 1]

def cell_062():
    _state.results_df.loc[len(_state.results_df)] = ['SVM', _state.precision_score(_state.y_test, _state.y_pred_svm, pos_label='Yes') * 100, _state.recall_score(_state.y_test, _state.y_pred_svm, pos_label='Yes') * 100, _state.f1_score(_state.y_test, _state.y_pred_svm, pos_label='Yes') * 100, _state.roc_auc_score((_state.y_test == 'Yes').astype(int), _state.y_proba_svm) * 100]

def cell_063():
    return _state.models.append({'name': 'SVM', 'y_true': _state.y_test, 'y_pred': _state.y_pred_svm})

def cell_064():
    _state.xgb_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor), ('model', _state.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])

def cell_065():
    _state.y_train_xgb = _state.y_train.map({'No': 0, 'Yes': 1})
    _state.y_test_xgb = _state.y_test.map({'No': 0, 'Yes': 1})

def cell_066():
    _state.xgb_pipeline.fit(_state.X_train, _state.y_train_xgb)
    _state.y_pred_xgb = _state.xgb_pipeline.predict(_state.X_test)
    _state.y_proba_xgb = _state.xgb_pipeline.predict_proba(_state.X_test)[:, 1]

def cell_067():
    _state.results_df.loc[len(_state.results_df)] = ['XGBoost', _state.precision_score(_state.y_test_xgb, _state.y_pred_xgb, pos_label=1) * 100, _state.recall_score(_state.y_test_xgb, _state.y_pred_xgb, pos_label=1) * 100, _state.f1_score(_state.y_test_xgb, _state.y_pred_xgb, pos_label=1) * 100, _state.roc_auc_score(_state.y_test_xgb, _state.y_proba_xgb) * 100]

def cell_068():
    _state.y_pred_xgb_labels = _state.pd.Series(_state.y_pred_xgb).map({0: 'No', 1: 'Yes'})
    _state.y_test_xgb_labels = _state.pd.Series(_state.y_test_xgb).map({0: 'No', 1: 'Yes'})
    return _state.models.append({'name': 'XGBoost', 'y_true': _state.y_test_xgb_labels, 'y_pred': _state.y_pred_xgb_labels})

def cell_069():
    return _state.results_df

def cell_070():
    return _state.plot_all_confusion_matrices(_state.models)

def cell_072():
    _state.X2 = _state.df_clean.drop(columns=['customerID', 'Churn'])
    _state.y2 = _state.df_clean['Churn']
    return _state.X2['Cluster'].dtype

def cell_073():
    _state.X2_train, _state.X2_test, _state.y2_train, _state.y2_test = _state.train_test_split(_state.X2, _state.y2, test_size=0.2, random_state=42, stratify=_state.y)

def cell_074():
    _state.numeric_features = _state.X2_train.select_dtypes(include=['int64', 'int32', 'float64']).columns.tolist()
    _state.categorical_features = _state.X2_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', _state.numeric_features)
    return print('Categorical:', _state.categorical_features)

def cell_075():
    _state.numeric_pipeline = _state.Pipeline([('imputer', _state.SimpleImputer(strategy='median')), ('scaler', _state.StandardScaler())])
    _state.categorical_pipeline = _state.Pipeline([('imputer', _state.SimpleImputer(strategy='most_frequent')), ('encoder', _state.OneHotEncoder(handle_unknown='ignore'))])

def cell_076():
    _state.preprocessor_Cluster = _state.ColumnTransformer([('num', _state.numeric_pipeline, _state.numeric_features), ('cat', _state.categorical_pipeline, _state.categorical_features)])

def cell_077():
    _state.results_df_Cluster = _state.pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    _state.models = []

def cell_078():
    _state.logistic_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor_Cluster), ('model', _state.LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])

def cell_079():
    _state.logistic_pipeline.fit(_state.X2_train, _state.y2_train)
    return _state.logistic_pipeline.predict(_state.X2_test)

def cell_080():
    _state.y2_pred = _state.logistic_pipeline.predict(_state.X2_test)
    _state.y2_proba = _state.logistic_pipeline.predict_proba(_state.X2_test)[:, 1]

def cell_081():
    _state.results_df_Cluster.loc[len(_state.results_df_Cluster)] = ['Logistic Regression', _state.precision_score(_state.y2_test, _state.y2_pred, pos_label='Yes') * 100, _state.recall_score(_state.y2_test, _state.y2_pred, pos_label='Yes') * 100, _state.f1_score(_state.y2_test, _state.y2_pred, pos_label='Yes') * 100, _state.roc_auc_score((_state.y2_test == 'Yes').astype(int), _state.y_proba) * 100]

def cell_082():
    return _state.models.append({'name': 'Logistic Regression', 'y_true': _state.y2_test, 'y_pred': _state.y2_pred})

def cell_083():
    _state.decision_tree_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor_Cluster), ('model', _state.DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])

def cell_084():
    _state.decision_tree_pipeline.fit(_state.X2_train, _state.y2_train)
    _state.y2_pred_dt = _state.decision_tree_pipeline.predict(_state.X2_test)
    _state.y2_proba_dt = _state.decision_tree_pipeline.predict_proba(_state.X2_test)[:, 1]

def cell_085():
    _state.results_df_Cluster.loc[len(_state.results_df_Cluster)] = ['Decision Tree', _state.precision_score(_state.y2_test, _state.y2_pred_dt, pos_label='Yes') * 100, _state.recall_score(_state.y2_test, _state.y2_pred_dt, pos_label='Yes') * 100, _state.f1_score(_state.y2_test, _state.y2_pred_dt, pos_label='Yes') * 100, _state.roc_auc_score((_state.y2_test == 'Yes').astype(int), _state.y2_proba_dt) * 100]

def cell_086():
    return _state.models.append({'name': 'Decision Tree', 'y_true': _state.y2_test, 'y_pred': _state.y2_pred_dt})

def cell_087():
    _state.random_forest_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor_Cluster), ('model', _state.RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])

def cell_088():
    _state.random_forest_pipeline.fit(_state.X2_train, _state.y2_train)
    _state.y2_pred_rf = _state.random_forest_pipeline.predict(_state.X2_test)
    _state.y2_proba_rf = _state.random_forest_pipeline.predict_proba(_state.X2_test)[:, 1]

def cell_089():
    _state.results_df_Cluster.loc[len(_state.results_df_Cluster)] = ['Random Forest', _state.precision_score(_state.y2_test, _state.y2_pred_rf, pos_label='Yes') * 100, _state.recall_score(_state.y2_test, _state.y2_pred_rf, pos_label='Yes') * 100, _state.f1_score(_state.y2_test, _state.y2_pred_rf, pos_label='Yes') * 100, _state.roc_auc_score((_state.y2_test == 'Yes').astype(int), _state.y2_proba_rf) * 100]

def cell_090():
    return _state.models.append({'name': 'Random Forest', 'y_true': _state.y2_test, 'y_pred': _state.y2_pred_rf})

def cell_091():
    _state.svm_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor_Cluster), ('model', _state.SVC(class_weight='balanced', probability=True, random_state=42))])

def cell_092():
    _state.svm_pipeline.fit(_state.X2_train, _state.y2_train)
    _state.y2_pred_svm = _state.svm_pipeline.predict(_state.X2_test)
    _state.y2_proba_svm = _state.svm_pipeline.predict_proba(_state.X2_test)[:, 1]

def cell_093():
    _state.results_df_Cluster.loc[len(_state.results_df_Cluster)] = ['SVM', _state.precision_score(_state.y2_test, _state.y2_pred_svm, pos_label='Yes') * 100, _state.recall_score(_state.y2_test, _state.y2_pred_svm, pos_label='Yes') * 100, _state.f1_score(_state.y2_test, _state.y2_pred_svm, pos_label='Yes') * 100, _state.roc_auc_score((_state.y2_test == 'Yes').astype(int), _state.y2_proba_svm) * 100]

def cell_094():
    return _state.models.append({'name': 'SVM', 'y_true': _state.y2_test, 'y_pred': _state.y2_pred_svm})

def cell_095():
    _state.xgb_pipeline = _state.Pipeline([('preprocessor', _state.preprocessor_Cluster), ('model', _state.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])

def cell_096():
    _state.y2_train_xgb = _state.y2_train.map({'No': 0, 'Yes': 1})
    _state.y2_test_xgb = _state.y2_test.map({'No': 0, 'Yes': 1})

def cell_097():
    _state.xgb_pipeline.fit(_state.X2_train, _state.y2_train_xgb)
    _state.y2_pred_xgb = _state.xgb_pipeline.predict(_state.X2_test)
    _state.y2_proba_xgb = _state.xgb_pipeline.predict_proba(_state.X2_test)[:, 1]

def cell_098():
    _state.results_df_Cluster.loc[len(_state.results_df_Cluster)] = ['XGBoost', _state.precision_score(_state.y2_test_xgb, _state.y2_pred_xgb, pos_label=1) * 100, _state.recall_score(_state.y2_test_xgb, _state.y2_pred_xgb, pos_label=1) * 100, _state.f1_score(_state.y2_test_xgb, _state.y2_pred_xgb, pos_label=1) * 100, _state.roc_auc_score(_state.y2_test_xgb, _state.y2_proba_xgb) * 100]

def cell_099():
    _state.y2_pred_xgb_labels = _state.pd.Series(_state.y2_pred_xgb).map({0: 'No', 1: 'Yes'})
    _state.y2_test_xgb_labels = _state.pd.Series(_state.y2_test_xgb).map({0: 'No', 1: 'Yes'})
    return _state.models.append({'name': 'XGBoost', 'y_true': _state.y2_test_xgb_labels, 'y_pred': _state.y2_pred_xgb_labels})

def cell_100():
    return _state.results_df

def cell_101():
    return _state.results_df_Cluster

def cell_102():
    return _state.plot_all_confusion_matrices(_state.models)


def train_churn_models():
    """Run this notebook stage in the shared session."""
    cell_037()
    cell_038()
    cell_039()
    cell_040()
    cell_041()
    cell_042()
    cell_043()
    cell_044()
    cell_045()
    cell_046()
    cell_047()
    cell_048()
    cell_049()
    cell_051()
    cell_052()
    cell_053()
    cell_054()
    cell_056()
    cell_057()
    cell_058()
    cell_059()
    cell_060()
    cell_061()
    cell_062()
    cell_063()
    cell_064()
    cell_065()
    cell_066()
    cell_067()
    cell_068()
    cell_069()
    cell_070()
    cell_072()
    cell_073()
    cell_074()
    cell_075()
    cell_076()
    cell_077()
    cell_078()
    cell_079()
    cell_080()
    cell_081()
    cell_082()
    cell_083()
    cell_084()
    cell_085()
    cell_086()
    cell_087()
    cell_088()
    cell_089()
    cell_090()
    cell_091()
    cell_092()
    cell_093()
    cell_094()
    cell_095()
    cell_096()
    cell_097()
    cell_098()
    cell_099()
    cell_100()
    cell_101()
    cell_102()
