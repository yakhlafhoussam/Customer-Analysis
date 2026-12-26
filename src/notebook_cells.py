"""Cell-by-cell reference from the original notebook.

The functions share module state and must be called in notebook order.
The production DAG uses the refactored stage modules instead.
"""
from src.config import RAW_DATA, CLEAN_DATA


def cell_001():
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


def cell_002():
    global DATA_PATH, df_raw
    DATA_PATH = str(RAW_DATA)
    df_raw = pd.read_csv(DATA_PATH)
    return print(f'Dataset shape: {df_raw.shape}')


def cell_003():
    print('===== TYPES DES COLONNES =====')
    return print(df_raw.dtypes)


def cell_004():
    return df_raw.columns.tolist()


def cell_005():
    return df_raw.describe()


def cell_006():
    global col
    print('===== FREQUENCES =====')
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']:
        print(f'\n--- {col} ---')
        print(df_raw[col].value_counts())


def cell_007():
    df_raw['TotalCharges'] = pd.to_numeric(df_raw['TotalCharges'], errors='coerce')
    return df_raw['TotalCharges'].dtype


def cell_008():
    print('\n===== VALEURS MANQUANTES =====')
    return print(df_raw.isnull().sum())


def cell_009():
    global df_clean
    df_clean = df_raw.copy()
    return df_clean[df_clean['TotalCharges'].isna()].head(10)


def cell_011():
    df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(0)


def cell_012():
    global services
    services = ['PhoneService', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    df_clean['total_service'] = (df_clean[services] == 'Yes').sum(axis=1)
    return df_clean.head(10)


def cell_013():
    global bins, labels
    bins = [-1, 12, 36, 60, 72]
    labels = ['Short_Term', 'Mid_Term', 'Long_Term', 'Very_Long_Term']
    df_clean['client_type'] = pd.cut(df_clean['tenure'], bins=bins, labels=labels)
    return df_clean.head(10)


def cell_014():
    global col, columns
    columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for col in columns:
        plt.figure(figsize=(10, 4))
        plt.boxplot(df_clean[col], vert=False)
        plt.xlabel(col)
        plt.title(f'Boxplot de {col}')
        plt.show()


def cell_015():
    global X, binary_cols, col
    df_clean.to_csv(str(CLEAN_DATA), index=False)
    X = df_clean.copy()
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        X[col] = X[col].map({'No': 0, 'Yes': 1, 'Female': 0, 'Male': 1})


def cell_016():
    X['Contract'] = X['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})


def cell_017():
    global X, cat_cols
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'PaymentMethod', 'client_type']
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)


def cell_018():
    global X_scaled, num_scale, scaler
    X_scaled = X.copy()
    num_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X_scaled[num_scale] = scaler.fit_transform(X_scaled[num_scale])
    return X_scaled.head(10)


def cell_020():
    global X_scaled
    X_scaled = X_scaled.drop(columns=['customerID', 'Churn'])
    return X_scaled.head()


def cell_021():
    global K_range, inertias, k, kmeans, kmeans_labels, score, silhouette_scores
    inertias = []
    silhouette_scores = []
    K_range = range(2, 11)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        kmeans_labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, kmeans_labels)
        silhouette_scores.append(score)


def cell_022():
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertias, marker='o')
    plt.xlabel('Nombre de clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Méthode Elbow')
    return plt.show()


def cell_023():
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, silhouette_scores, marker='o')
    plt.xlabel('Nombre de clusters (K)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score selon le nombre de clusters')
    return plt.show()


def cell_024():
    global results
    results = pd.DataFrame({'K': list(K_range), 'Inertia': inertias, 'Silhouette Score': silhouette_scores})
    return results


def cell_025():
    global agglo, agglo_ch, agglo_db, agglo_labels, agglo_silhouette
    agglo = AgglomerativeClustering(n_clusters=3)
    agglo_labels = agglo.fit_predict(X_scaled)
    agglo_silhouette = silhouette_score(X_scaled, agglo_labels)
    print('Silhouette Score:', agglo_silhouette)
    agglo_db = davies_bouldin_score(X_scaled, agglo_labels)
    print('Davies-Bouldin:', agglo_db)
    agglo_ch = calinski_harabasz_score(X_scaled, agglo_labels)
    return print('Calinski-Harabasz:', agglo_ch)


def cell_026():
    global DBSCAN_labels, DBSCAN_labels_valid, X_scaled_valid, calinski, davies, dbscan, dbscan_results, eps, mask, min_samples, n_clusters, n_noise, results, silhouette
    results = []
    for eps in [1.5, 1.7, 1.9, 2.1, 2.3, 2.5]:
        for min_samples in [3, 5, 10, 15, 20]:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            DBSCAN_labels = dbscan.fit_predict(X_scaled)
            n_clusters = len(set(DBSCAN_labels)) - (1 if -1 in DBSCAN_labels else 0)
            n_noise = (DBSCAN_labels == -1).sum()
            if n_clusters >= 2:
                mask = DBSCAN_labels != -1
                X_scaled_valid = X_scaled[mask]
                DBSCAN_labels_valid = DBSCAN_labels[mask]
                if len(set(DBSCAN_labels_valid)) >= 2:
                    silhouette = silhouette_score(X_scaled_valid, DBSCAN_labels_valid)
                    davies = davies_bouldin_score(X_scaled_valid, DBSCAN_labels_valid)
                    calinski = calinski_harabasz_score(X_scaled_valid, DBSCAN_labels_valid)
                else:
                    silhouette = None
                    davies = None
                    calinski = None
            else:
                silhouette = None
                davies = None
                calinski = None
            results.append({'eps': eps, 'min_samples': min_samples, 'clusters': n_clusters, 'noise': n_noise, 'silhouette': silhouette, 'davies_bouldin': davies, 'calinski_harabasz': calinski})
    dbscan_results = pd.DataFrame(results)
    return dbscan_results.sort_values(by='silhouette', ascending=False).head(10)


def cell_028():
    global kmeans, kmeans_labels
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)


def cell_029():
    df_clean['Cluster'] = kmeans_labels
    return df_clean['Cluster'].value_counts().sort_index()


def cell_030():
    global cluster_profile
    cluster_profile = df_clean.groupby('Cluster')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean()
    return cluster_profile


def cell_031():
    global ct
    ct = pd.crosstab(df_clean['Cluster'], df_clean['Contract'], normalize='index') * 100
    return ct


def cell_032():
    global service
    service = pd.crosstab(df_clean['Cluster'], df_clean['InternetService'], normalize='index') * 100
    return service


def cell_033():
    global X_pca, pca
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=kmeans_labels, s=50, palette='Set1', alpha=0.7)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('K-Means Clusters - PCA')
    return plt.show()


def cell_034():
    global cluster_counts
    cluster_counts = df_clean['Cluster'].value_counts().sort_index()
    return cluster_counts


def cell_035():
    global cluster_percentage
    cluster_percentage = df_clean['Cluster'].value_counts(normalize=True).sort_index().mul(100).round(2)
    return cluster_percentage


def cell_036():
    return df_clean.head(10)


def cell_037():
    global X, y
    X = df_clean.drop(columns=['customerID', 'Churn', 'Cluster'])
    y = df_clean['Churn']


def cell_038():
    print(y.value_counts())
    return print(y.value_counts(normalize=True).mul(100).round(2))


def cell_039():
    global X_test, X_train, y_test, y_train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def cell_040():
    global categorical_features, numeric_features
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', numeric_features)
    return print('Categorical:', categorical_features)


def cell_041():
    global categorical_pipeline, numeric_pipeline
    numeric_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])


def cell_042():
    global preprocessor
    preprocessor = ColumnTransformer([('num', numeric_pipeline, numeric_features), ('cat', categorical_pipeline, categorical_features)])


def cell_043():
    global models, results_df
    results_df = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    models = []


def cell_044():
    global plot_all_confusion_matrices

    def plot_all_confusion_matrices(models):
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
        plt.show()


def cell_045():
    global logistic_pipeline
    logistic_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])


def cell_046():
    logistic_pipeline.fit(X_train, y_train)
    return logistic_pipeline.predict(X_test)


def cell_047():
    global y_pred, y_proba
    y_pred = logistic_pipeline.predict(X_test)
    y_proba = logistic_pipeline.predict_proba(X_test)[:, 1]


def cell_048():
    results_df.loc[len(results_df)] = ['Logistic Regression', precision_score(y_test, y_pred, pos_label='Yes') * 100, recall_score(y_test, y_pred, pos_label='Yes') * 100, f1_score(y_test, y_pred, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba) * 100]


def cell_049():
    return models.append({'name': 'Logistic Regression', 'y_true': y_test, 'y_pred': y_pred})


def cell_051():
    global decision_tree_pipeline
    decision_tree_pipeline = Pipeline([('preprocessor', preprocessor), ('model', DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])


def cell_052():
    global y_pred_dt, y_proba_dt
    decision_tree_pipeline.fit(X_train, y_train)
    y_pred_dt = decision_tree_pipeline.predict(X_test)
    y_proba_dt = decision_tree_pipeline.predict_proba(X_test)[:, 1]


def cell_053():
    results_df.loc[len(results_df)] = ['Decision Tree', precision_score(y_test, y_pred_dt, pos_label='Yes') * 100, recall_score(y_test, y_pred_dt, pos_label='Yes') * 100, f1_score(y_test, y_pred_dt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_dt) * 100]


def cell_054():
    return models.append({'name': 'Decision Tree', 'y_true': y_test, 'y_pred': y_pred_dt})


def cell_056():
    global random_forest_pipeline
    random_forest_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])


def cell_057():
    global y_pred_rf, y_proba_rf
    random_forest_pipeline.fit(X_train, y_train)
    y_pred_rf = random_forest_pipeline.predict(X_test)
    y_proba_rf = random_forest_pipeline.predict_proba(X_test)[:, 1]


def cell_058():
    results_df.loc[len(results_df)] = ['Random Forest', precision_score(y_test, y_pred_rf, pos_label='Yes') * 100, recall_score(y_test, y_pred_rf, pos_label='Yes') * 100, f1_score(y_test, y_pred_rf, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_rf) * 100]


def cell_059():
    return models.append({'name': 'Random Forest', 'y_true': y_test, 'y_pred': y_pred_rf})


def cell_060():
    global svm_pipeline
    svm_pipeline = Pipeline([('preprocessor', preprocessor), ('model', SVC(class_weight='balanced', probability=True, random_state=42))])


def cell_061():
    global y_pred_svm, y_proba_svm
    svm_pipeline.fit(X_train, y_train)
    y_pred_svm = svm_pipeline.predict(X_test)
    y_proba_svm = svm_pipeline.predict_proba(X_test)[:, 1]


def cell_062():
    results_df.loc[len(results_df)] = ['SVM', precision_score(y_test, y_pred_svm, pos_label='Yes') * 100, recall_score(y_test, y_pred_svm, pos_label='Yes') * 100, f1_score(y_test, y_pred_svm, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_svm) * 100]


def cell_063():
    return models.append({'name': 'SVM', 'y_true': y_test, 'y_pred': y_pred_svm})


def cell_064():
    global xgb_pipeline
    xgb_pipeline = Pipeline([('preprocessor', preprocessor), ('model', XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])


def cell_065():
    global y_test_xgb, y_train_xgb
    y_train_xgb = y_train.map({'No': 0, 'Yes': 1})
    y_test_xgb = y_test.map({'No': 0, 'Yes': 1})


def cell_066():
    global y_pred_xgb, y_proba_xgb
    xgb_pipeline.fit(X_train, y_train_xgb)
    y_pred_xgb = xgb_pipeline.predict(X_test)
    y_proba_xgb = xgb_pipeline.predict_proba(X_test)[:, 1]


def cell_067():
    results_df.loc[len(results_df)] = ['XGBoost', precision_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, recall_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, f1_score(y_test_xgb, y_pred_xgb, pos_label=1) * 100, roc_auc_score(y_test_xgb, y_proba_xgb) * 100]


def cell_068():
    global y_pred_xgb_labels, y_test_xgb_labels
    y_pred_xgb_labels = pd.Series(y_pred_xgb).map({0: 'No', 1: 'Yes'})
    y_test_xgb_labels = pd.Series(y_test_xgb).map({0: 'No', 1: 'Yes'})
    return models.append({'name': 'XGBoost', 'y_true': y_test_xgb_labels, 'y_pred': y_pred_xgb_labels})


def cell_069():
    return results_df


def cell_070():
    return plot_all_confusion_matrices(models)


def cell_072():
    global X2, y2
    X2 = df_clean.drop(columns=['customerID', 'Churn'])
    y2 = df_clean['Churn']
    return X2['Cluster'].dtype


def cell_073():
    global X2_test, X2_train, y2_test, y2_train
    X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42, stratify=y)


def cell_074():
    global categorical_features, numeric_features
    numeric_features = X2_train.select_dtypes(include=['int64', 'int32', 'float64']).columns.tolist()
    categorical_features = X2_train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    print('Numerical:', numeric_features)
    return print('Categorical:', categorical_features)


def cell_075():
    global categorical_pipeline, numeric_pipeline
    numeric_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))])


def cell_076():
    global preprocessor_Cluster
    preprocessor_Cluster = ColumnTransformer([('num', numeric_pipeline, numeric_features), ('cat', categorical_pipeline, categorical_features)])


def cell_077():
    global models, results_df_Cluster
    results_df_Cluster = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])
    models = []


def cell_078():
    global logistic_pipeline
    logistic_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])


def cell_079():
    logistic_pipeline.fit(X2_train, y2_train)
    return logistic_pipeline.predict(X2_test)


def cell_080():
    global y2_pred, y2_proba
    y2_pred = logistic_pipeline.predict(X2_test)
    y2_proba = logistic_pipeline.predict_proba(X2_test)[:, 1]


def cell_081():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Logistic Regression', precision_score(y2_test, y2_pred, pos_label='Yes') * 100, recall_score(y2_test, y2_pred, pos_label='Yes') * 100, f1_score(y2_test, y2_pred, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y_proba) * 100]


def cell_082():
    return models.append({'name': 'Logistic Regression', 'y_true': y2_test, 'y_pred': y2_pred})


def cell_083():
    global decision_tree_pipeline
    decision_tree_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', DecisionTreeClassifier(class_weight='balanced', random_state=42, max_depth=5))])


def cell_084():
    global y2_pred_dt, y2_proba_dt
    decision_tree_pipeline.fit(X2_train, y2_train)
    y2_pred_dt = decision_tree_pipeline.predict(X2_test)
    y2_proba_dt = decision_tree_pipeline.predict_proba(X2_test)[:, 1]


def cell_085():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Decision Tree', precision_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_dt, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_dt) * 100]


def cell_086():
    return models.append({'name': 'Decision Tree', 'y_true': y2_test, 'y_pred': y2_pred_dt})


def cell_087():
    global random_forest_pipeline
    random_forest_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced', random_state=42, n_jobs=-1))])


def cell_088():
    global y2_pred_rf, y2_proba_rf
    random_forest_pipeline.fit(X2_train, y2_train)
    y2_pred_rf = random_forest_pipeline.predict(X2_test)
    y2_proba_rf = random_forest_pipeline.predict_proba(X2_test)[:, 1]


def cell_089():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['Random Forest', precision_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_rf, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_rf) * 100]


def cell_090():
    return models.append({'name': 'Random Forest', 'y_true': y2_test, 'y_pred': y2_pred_rf})


def cell_091():
    global svm_pipeline
    svm_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', SVC(class_weight='balanced', probability=True, random_state=42))])


def cell_092():
    global y2_pred_svm, y2_proba_svm
    svm_pipeline.fit(X2_train, y2_train)
    y2_pred_svm = svm_pipeline.predict(X2_test)
    y2_proba_svm = svm_pipeline.predict_proba(X2_test)[:, 1]


def cell_093():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['SVM', precision_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, recall_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, f1_score(y2_test, y2_pred_svm, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y2_proba_svm) * 100]


def cell_094():
    return models.append({'name': 'SVM', 'y_true': y2_test, 'y_pred': y2_pred_svm})


def cell_095():
    global xgb_pipeline
    xgb_pipeline = Pipeline([('preprocessor', preprocessor_Cluster), ('model', XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='logloss', n_jobs=-1))])


def cell_096():
    global y2_test_xgb, y2_train_xgb
    y2_train_xgb = y2_train.map({'No': 0, 'Yes': 1})
    y2_test_xgb = y2_test.map({'No': 0, 'Yes': 1})


def cell_097():
    global y2_pred_xgb, y2_proba_xgb
    xgb_pipeline.fit(X2_train, y2_train_xgb)
    y2_pred_xgb = xgb_pipeline.predict(X2_test)
    y2_proba_xgb = xgb_pipeline.predict_proba(X2_test)[:, 1]


def cell_098():
    results_df_Cluster.loc[len(results_df_Cluster)] = ['XGBoost', precision_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, recall_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, f1_score(y2_test_xgb, y2_pred_xgb, pos_label=1) * 100, roc_auc_score(y2_test_xgb, y2_proba_xgb) * 100]


def cell_099():
    global y2_pred_xgb_labels, y2_test_xgb_labels
    y2_pred_xgb_labels = pd.Series(y2_pred_xgb).map({0: 'No', 1: 'Yes'})
    y2_test_xgb_labels = pd.Series(y2_test_xgb).map({0: 'No', 1: 'Yes'})
    return models.append({'name': 'XGBoost', 'y_true': y2_test_xgb_labels, 'y_pred': y2_pred_xgb_labels})


def cell_100():
    return results_df


def cell_101():
    return results_df_Cluster


def cell_102():
    return plot_all_confusion_matrices(models)


def cell_104():
    global results_df_optimize
    results_df_optimize = pd.DataFrame(columns=['Model', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'])


def cell_105():
    global cv
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def cell_106():
    global rf_pipeline
    rf_pipeline = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1))])


def cell_107():
    global param_grid_rf
    param_grid_rf = {'model__n_estimators': [50, 100, 200, 300], 'model__max_depth': [5, 10, 15, None], 'model__min_samples_split': [2, 5, 10, 15, 20], 'model__min_samples_leaf': [1, 2, 4, 6, 8, 10]}


def cell_108():
    global f1_yes
    f1_yes = make_scorer(f1_score, pos_label='Yes')


def cell_109():
    global grid_rf
    grid_rf = GridSearchCV(estimator=rf_pipeline, param_grid=param_grid_rf, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)


def cell_110():
    return grid_rf.fit(X_train, y_train)


def cell_111():
    print('Best parameters:')
    return print(grid_rf.best_params_)


def cell_112():
    global best_rf, y_pred_rf_opt, y_proba_rf_opt
    best_rf = grid_rf.best_estimator_
    y_pred_rf_opt = best_rf.predict(X_test)
    y_proba_rf_opt = best_rf.predict_proba(X_test)[:, 1]


def cell_113():
    results_df_optimize.loc[len(results_df_optimize)] = ['Random Forest', precision_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_rf_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_rf_opt) * 100]


def cell_115():
    global param_grid_svm
    param_grid_svm = {'model__C': [0.1, 1, 10, 100], 'model__gamma': ['scale', 'auto', 0.01, 0.1, 1], 'model__kernel': ['linear', 'poly', 'rbf', 'sigmoid', 'precomputed']}


def cell_116():
    global grid_svm
    grid_svm = GridSearchCV(estimator=svm_pipeline, param_grid=param_grid_svm, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)


def cell_117():
    return grid_svm.fit(X2_train, y2_train)


def cell_118():
    print('Best parameters:')
    return print(grid_svm.best_params_)


def cell_119():
    global best_svm, y_pred_svm_opt, y_proba_svm_opt
    best_svm = grid_svm.best_estimator_
    y_pred_svm_opt = best_svm.predict(X2_test)
    y_proba_svm_opt = best_svm.predict_proba(X2_test)[:, 1]


def cell_120():
    results_df_optimize.loc[len(results_df_optimize)] = ['SVM', precision_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, recall_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, f1_score(y2_test, y_pred_svm_opt, pos_label='Yes') * 100, roc_auc_score((y2_test == 'Yes').astype(int), y_proba_svm_opt) * 100]


def cell_122():
    global logreg_pipeline
    logreg_pipeline = Pipeline([('preprocessor', preprocessor), ('model', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42))])


def cell_123():
    global param_grid_logreg
    param_grid_logreg = {'model__C': [0.01, 0.1, 1, 10, 100], 'model__solver': ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky', 'sag', 'saga'], 'model__penalty': ['l1', 'l2', 'elasticnet']}


def cell_124():
    global grid_logreg
    grid_logreg = GridSearchCV(estimator=logreg_pipeline, param_grid=param_grid_logreg, cv=cv, scoring=f1_yes, n_jobs=-1, verbose=1)


def cell_125():
    return grid_logreg.fit(X_train, y_train)


def cell_126():
    print('Best parameters:')
    return print(grid_logreg.best_params_)


def cell_127():
    global best_logreg, y_pred_logreg_opt, y_proba_logreg_opt
    best_logreg = grid_logreg.best_estimator_
    y_pred_logreg_opt = best_logreg.predict(X_test)
    y_proba_logreg_opt = best_logreg.predict_proba(X_test)[:, 1]


def cell_128():
    results_df_optimize.loc[len(results_df_optimize)] = ['Logistic Regression', precision_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, recall_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, f1_score(y_test, y_pred_logreg_opt, pos_label='Yes') * 100, roc_auc_score((y_test == 'Yes').astype(int), y_proba_logreg_opt) * 100]


def cell_129():
    return results_df


def cell_130():
    return results_df_optimize


def notebook_preprocessing():
    """Run original cells in order after preceding notebook stages."""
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

def notebook_segmentation():
    """Run original cells in order after preceding notebook stages."""
    cell_020()
    cell_021()
    cell_022()
    cell_023()
    cell_024()
    cell_025()
    cell_026()
    cell_028()
    cell_029()
    cell_030()
    cell_031()
    cell_032()
    cell_033()
    cell_034()
    cell_035()
    cell_036()

def notebook_modeling():
    """Run original cells in order after preceding notebook stages."""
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

def notebook_tuning():
    """Run original cells in order after preceding notebook stages."""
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
