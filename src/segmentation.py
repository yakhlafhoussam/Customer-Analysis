"""Stage 2 — compare clustering methods and profile K-Means segments."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

from src.config import CLEAN_DATA, CLUSTERED_DATA, RUN_OUTPUT, RANDOM_STATE
from src.io_utils import save_table, save_figure, save_json


def clustering_features(frame):
    features = frame.drop(columns=["customerID", "Churn", "Cluster"], errors="ignore").copy()
    binary = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for column in binary:
        features[column] = features[column].map({"No": 0, "Yes": 1, "Female": 0, "Male": 1})
    features["Contract"] = features["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})
    categorical = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                   "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                   "PaymentMethod", "client_type"]
    features = pd.get_dummies(features, columns=categorical, dtype=int)
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    features[numeric] = StandardScaler().fit_transform(features[numeric])
    return features


def cluster_metrics(features, labels):
    return {
        "silhouette": silhouette_score(features, labels),
        "davies_bouldin": davies_bouldin_score(features, labels),
        "calinski_harabasz": calinski_harabasz_score(features, labels),
    }


def compare_kmeans(features, output):
    rows = []
    for k in range(2, 11):
        estimator = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = estimator.fit_predict(features)
        rows.append({"K": k, "inertia": estimator.inertia_, **cluster_metrics(features, labels)})
    scores = pd.DataFrame(rows)
    save_table(scores, output / "kmeans_scores.csv")
    for metric in ["inertia", "silhouette"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(scores["K"], scores[metric], marker="o")
        ax.set(xlabel="Nombre de clusters (K)", ylabel=metric, title=f"K-Means — {metric}")
        save_figure(fig, output / f"kmeans_{metric}.png")
    return scores


def compare_other_clustering(features, output):
    labels = AgglomerativeClustering(n_clusters=3).fit_predict(features)
    save_json(cluster_metrics(features, labels), output / "agglomerative_scores.json")
    rows = []
    for eps in [1.5, 1.7, 1.9, 2.1, 2.3, 2.5]:
        for min_samples in [3, 5, 10, 15, 20]:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features)
            valid = labels != -1
            n_clusters = len(set(labels[valid]))
            metrics = {}
            if 2 <= n_clusters < valid.sum():
                metrics = cluster_metrics(features.loc[valid], labels[valid])
            rows.append({"eps": eps, "min_samples": min_samples, "clusters": n_clusters,
                         "noise": int((~valid).sum()), **metrics})
    save_table(pd.DataFrame(rows), output / "dbscan_scores.csv")


def assign_segments(frame, features):
    result = frame.copy()
    result["Cluster"] = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit_predict(features)
    return result


def profile_segments(frame, features, output):
    save_table(frame.groupby("Cluster")[["tenure", "MonthlyCharges", "TotalCharges"]].mean(),
               output / "cluster_means.csv", index=True)
    save_table(frame["Cluster"].value_counts().sort_index().rename("count"),
               output / "cluster_counts.csv", index=True)
    save_table(frame["Cluster"].value_counts(normalize=True).sort_index().mul(100).rename("percent"),
               output / "cluster_percent.csv", index=True)
    for column in ["Contract", "InternetService"]:
        table = pd.crosstab(frame["Cluster"], frame[column], normalize="index") * 100
        save_table(table, output / f"cluster_{column}_percent.csv", index=True)
    coords = PCA(n_components=2).fit_transform(features)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=frame["Cluster"],
                    palette="Set1", alpha=0.7, ax=ax)
    ax.set(xlabel="PC1", ylabel="PC2", title="K-Means Clusters — PCA")
    save_figure(fig, output / "kmeans_pca.png")


def segment_customers(clean_path=CLEAN_DATA, clustered_path=CLUSTERED_DATA, output=RUN_OUTPUT / "segmentation"):
    """Run the segmentation stage for the DAG."""
    frame = pd.read_csv(clean_path)
    features = clustering_features(frame)
    compare_kmeans(features, output)
    compare_other_clustering(features, output)
    clustered = assign_segments(frame, features)
    profile_segments(clustered, features, output)
    save_table(clustered, clustered_path)
    return str(clustered_path)
