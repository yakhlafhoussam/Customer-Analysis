"""Code from notebook 02, in cell order."""
from importlib import import_module
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

def remove_clustering_targets():
    global X_scaled
    X_scaled = X_scaled.drop(columns=['customerID', 'Churn'])
    return X_scaled.head()

def compare_kmeans():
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

def plot_elbow():
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, inertias, marker='o')
    plt.xlabel('Nombre de clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Méthode Elbow')
    return plt.show()

def plot_silhouette():
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, silhouette_scores, marker='o')
    plt.xlabel('Nombre de clusters (K)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score selon le nombre de clusters')
    return plt.show()

def show_kmeans_scores():
    global results
    results = pd.DataFrame({'K': list(K_range), 'Inertia': inertias, 'Silhouette Score': silhouette_scores})
    return results

def evaluate_agglomerative():
    global agglo, agglo_ch, agglo_db, agglo_labels, agglo_silhouette
    agglo = AgglomerativeClustering(n_clusters=3)
    agglo_labels = agglo.fit_predict(X_scaled)
    agglo_silhouette = silhouette_score(X_scaled, agglo_labels)
    print('Silhouette Score:', agglo_silhouette)
    agglo_db = davies_bouldin_score(X_scaled, agglo_labels)
    print('Davies-Bouldin:', agglo_db)
    agglo_ch = calinski_harabasz_score(X_scaled, agglo_labels)
    return print('Calinski-Harabasz:', agglo_ch)

def compare_dbscan():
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

def fit_kmeans():
    global kmeans, kmeans_labels
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)

def assign_clusters():
    df_clean['Cluster'] = kmeans_labels
    return df_clean['Cluster'].value_counts().sort_index()

def profile_cluster_means():
    global cluster_profile
    cluster_profile = df_clean.groupby('Cluster')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean()
    return cluster_profile

def profile_cluster_contracts():
    global ct
    ct = pd.crosstab(df_clean['Cluster'], df_clean['Contract'], normalize='index') * 100
    return ct

def profile_cluster_internet():
    global service
    service = pd.crosstab(df_clean['Cluster'], df_clean['InternetService'], normalize='index') * 100
    return service

def plot_cluster_pca():
    global X_pca, pca
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=kmeans_labels, s=50, palette='Set1', alpha=0.7)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('K-Means Clusters - PCA')
    return plt.show()

def count_clusters():
    global cluster_counts
    cluster_counts = df_clean['Cluster'].value_counts().sort_index()
    return cluster_counts

def calculate_cluster_percentages():
    global cluster_percentage
    cluster_percentage = df_clean['Cluster'].value_counts(normalize=True).sort_index().mul(100).round(2)
    return cluster_percentage

def preview_clustered_data():
    return df_clean.head(10)

def setup_segmentation():
    global X_scaled, df_clean
    X_scaled = import_module('src.01_preprocessing').X_scaled
    df_clean = import_module('src.01_preprocessing').df_clean

def segment_customers():
    """Run this notebook stage in the shared session."""
    setup_segmentation()
    remove_clustering_targets()
    compare_kmeans()
    plot_elbow()
    plot_silhouette()
    show_kmeans_scores()
    evaluate_agglomerative()
    compare_dbscan()
    fit_kmeans()
    assign_clusters()
    profile_cluster_means()
    profile_cluster_contracts()
    profile_cluster_internet()
    plot_cluster_pca()
    count_clusters()
    calculate_cluster_percentages()
    preview_clustered_data()
