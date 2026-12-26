"""Code from notebook 02, in cell order."""
from src.preprocessing import _state


def cell_020():
    _state.X_scaled = _state.X_scaled.drop(columns=['customerID', 'Churn'])
    return _state.X_scaled.head()

def cell_021():
    _state.inertias = []
    _state.silhouette_scores = []
    _state.K_range = range(2, 11)
    for _state.k in _state.K_range:
        _state.kmeans = _state.KMeans(n_clusters=_state.k, random_state=42, n_init=10)
        _state.kmeans.fit(_state.X_scaled)
        _state.inertias.append(_state.kmeans.inertia_)
        _state.kmeans_labels = _state.kmeans.fit_predict(_state.X_scaled)
        _state.score = _state.silhouette_score(_state.X_scaled, _state.kmeans_labels)
        _state.silhouette_scores.append(_state.score)

def cell_022():
    _state.plt.figure(figsize=(8, 5))
    _state.plt.plot(_state.K_range, _state.inertias, marker='o')
    _state.plt.xlabel('Nombre de clusters (K)')
    _state.plt.ylabel('Inertia')
    _state.plt.title('Méthode Elbow')
    return _state.plt.show()

def cell_023():
    _state.plt.figure(figsize=(8, 5))
    _state.plt.plot(_state.K_range, _state.silhouette_scores, marker='o')
    _state.plt.xlabel('Nombre de clusters (K)')
    _state.plt.ylabel('Silhouette Score')
    _state.plt.title('Silhouette Score selon le nombre de clusters')
    return _state.plt.show()

def cell_024():
    _state.results = _state.pd.DataFrame({'K': list(_state.K_range), 'Inertia': _state.inertias, 'Silhouette Score': _state.silhouette_scores})
    return _state.results

def cell_025():
    _state.agglo = _state.AgglomerativeClustering(n_clusters=3)
    _state.agglo_labels = _state.agglo.fit_predict(_state.X_scaled)
    _state.agglo_silhouette = _state.silhouette_score(_state.X_scaled, _state.agglo_labels)
    print('Silhouette Score:', _state.agglo_silhouette)
    _state.agglo_db = _state.davies_bouldin_score(_state.X_scaled, _state.agglo_labels)
    print('Davies-Bouldin:', _state.agglo_db)
    _state.agglo_ch = _state.calinski_harabasz_score(_state.X_scaled, _state.agglo_labels)
    return print('Calinski-Harabasz:', _state.agglo_ch)

def cell_026():
    _state.results = []
    for _state.eps in [1.5, 1.7, 1.9, 2.1, 2.3, 2.5]:
        for _state.min_samples in [3, 5, 10, 15, 20]:
            _state.dbscan = _state.DBSCAN(eps=_state.eps, min_samples=_state.min_samples)
            _state.DBSCAN_labels = _state.dbscan.fit_predict(_state.X_scaled)
            _state.n_clusters = len(set(_state.DBSCAN_labels)) - (1 if -1 in _state.DBSCAN_labels else 0)
            _state.n_noise = (_state.DBSCAN_labels == -1).sum()
            if _state.n_clusters >= 2:
                _state.mask = _state.DBSCAN_labels != -1
                _state.X_scaled_valid = _state.X_scaled[_state.mask]
                _state.DBSCAN_labels_valid = _state.DBSCAN_labels[_state.mask]
                if len(set(_state.DBSCAN_labels_valid)) >= 2:
                    _state.silhouette = _state.silhouette_score(_state.X_scaled_valid, _state.DBSCAN_labels_valid)
                    _state.davies = _state.davies_bouldin_score(_state.X_scaled_valid, _state.DBSCAN_labels_valid)
                    _state.calinski = _state.calinski_harabasz_score(_state.X_scaled_valid, _state.DBSCAN_labels_valid)
                else:
                    _state.silhouette = None
                    _state.davies = None
                    _state.calinski = None
            else:
                _state.silhouette = None
                _state.davies = None
                _state.calinski = None
            _state.results.append({'eps': _state.eps, 'min_samples': _state.min_samples, 'clusters': _state.n_clusters, 'noise': _state.n_noise, 'silhouette': _state.silhouette, 'davies_bouldin': _state.davies, 'calinski_harabasz': _state.calinski})
    _state.dbscan_results = _state.pd.DataFrame(_state.results)
    return _state.dbscan_results.sort_values(by='silhouette', ascending=False).head(10)

def cell_028():
    _state.kmeans = _state.KMeans(n_clusters=3, random_state=42, n_init=10)
    _state.kmeans_labels = _state.kmeans.fit_predict(_state.X_scaled)

def cell_029():
    _state.df_clean['Cluster'] = _state.kmeans_labels
    return _state.df_clean['Cluster'].value_counts().sort_index()

def cell_030():
    _state.cluster_profile = _state.df_clean.groupby('Cluster')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean()
    return _state.cluster_profile

def cell_031():
    _state.ct = _state.pd.crosstab(_state.df_clean['Cluster'], _state.df_clean['Contract'], normalize='index') * 100
    return _state.ct

def cell_032():
    _state.service = _state.pd.crosstab(_state.df_clean['Cluster'], _state.df_clean['InternetService'], normalize='index') * 100
    return _state.service

def cell_033():
    _state.pca = _state.PCA(n_components=2)
    _state.X_pca = _state.pca.fit_transform(_state.X_scaled)
    _state.plt.figure(figsize=(8, 6))
    _state.sns.scatterplot(x=_state.X_pca[:, 0], y=_state.X_pca[:, 1], hue=_state.kmeans_labels, s=50, palette='Set1', alpha=0.7)
    _state.plt.xlabel('PC1')
    _state.plt.ylabel('PC2')
    _state.plt.title('K-Means Clusters - PCA')
    return _state.plt.show()

def cell_034():
    _state.cluster_counts = _state.df_clean['Cluster'].value_counts().sort_index()
    return _state.cluster_counts

def cell_035():
    _state.cluster_percentage = _state.df_clean['Cluster'].value_counts(normalize=True).sort_index().mul(100).round(2)
    return _state.cluster_percentage

def cell_036():
    return _state.df_clean.head(10)


def segment_customers():
    """Run this notebook stage in the shared session."""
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
