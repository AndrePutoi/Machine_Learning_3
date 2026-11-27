"""Algoritmos de clustering e métricas. Nenhuma função de ajuste recebe labels."""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn import metrics as M


def run_kmeans(X, k, seed=0):
    return KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(X)


def run_agglomerative(X, k, linkage="ward"):
    return AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)


def run_dbscan(X, eps, min_samples=3):
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)


def internal_metrics(X, labels):
    """Silhouette / Davies-Bouldin (ruído -1 excluído). NaN se <2 clusters."""
    m = labels != -1
    if len(set(labels[m])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan}
    return {"silhouette": M.silhouette_score(X[m], labels[m]),
            "davies_bouldin": M.davies_bouldin_score(X[m], labels[m])}


def external_metrics(ids, labels):
    """ARI/NMI/homogeneidade/completude. Só chamar depois de revelar as labels.
    O ruído do DBSCAN conta como um cluster próprio (penaliza)."""
    return {"ARI": M.adjusted_rand_score(ids, labels),
            "NMI": M.normalized_mutual_info_score(ids, labels),
            "homogeneity": M.homogeneity_score(ids, labels),
            "completeness": M.completeness_score(ids, labels)}


def run_som(X, grid=(10, 10), iters=5000, sigma=1.5, lr=0.5, seed=0):
    """SOM não supervisionado (minisom). Devolve (BMU (N,2), som)."""
    from minisom import MiniSom
    som = MiniSom(grid[0], grid[1], X.shape[1], sigma=sigma, learning_rate=lr, random_seed=seed)
    som.pca_weights_init(X)
    som.train_random(X, iters)
    return np.array([som.winner(x) for x in X]), som
