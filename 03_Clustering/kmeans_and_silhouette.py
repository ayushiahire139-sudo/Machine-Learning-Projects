"""Unsupervised learning: K-Means clustering, Elbow inertia, and Silhouette score."""

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def run_kmeans_analysis() -> None:
    X, _ = load_iris(return_X_y=True)
    X_scaled = StandardScaler().fit_transform(X)

    print("=== K-Means Clustering on Iris (k = 2 to 6) ===")
    print(f"{'k':>3} | {'Inertia':>10} | {'Silhouette':>10}")
    print("-" * 30)

    best_k, best_score = 2, -1.0
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"{k:>3} | {km.inertia_:10.2f} | {sil:10.4f}")
        if sil > best_score:
            best_score = sil
            best_k = k

    print(f"\nBest k by Silhouette Score: k={best_k} (score={best_score:.4f})")


if __name__ == "__main__":
    run_kmeans_analysis()
