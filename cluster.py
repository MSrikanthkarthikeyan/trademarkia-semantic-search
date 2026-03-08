import pickle
import numpy as np
from pathlib import Path
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
import json

CLUSTER_CACHE = "./cluster_results.pkl"
N_CLUSTERS = 15
FUZZY_M = 2.0
MAX_ITER = 150
TOL = 1e-4
RANDOM_STATE = 42


def fit_svd(embeddings: np.ndarray, n_components: int = 64):
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    reduced = svd.fit_transform(embeddings)
    return svd, normalize(reduced)


def apply_svd(svd, embeddings: np.ndarray):
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    reduced = svd.transform(embeddings)
    return normalize(reduced)


def fuzzy_cmeans(X: np.ndarray, c: int, m: float = 2.0, max_iter: int = 150, tol: float = 1e-4):
    np.random.seed(RANDOM_STATE)
    n = X.shape[0]
    U = np.random.dirichlet(np.ones(c), size=n).T

    for iteration in range(max_iter):
        Um = U ** m
        centroids = (Um @ X) / Um.sum(axis=1, keepdims=True)
        centroids = normalize(centroids)

        dist = cdist(X, centroids, metric="euclidean") ** 2
        dist = np.fmax(dist, 1e-10)

        inv_dist = 1.0 / dist
        U_new = (inv_dist ** (1.0 / (m - 1))) / (inv_dist ** (1.0 / (m - 1))).sum(axis=1, keepdims=True)
        U_new = U_new.T

        delta = np.linalg.norm(U_new - U)
        U = U_new
        if delta < tol:
            print(f"  FCM converged at iteration {iteration+1}")
            break

    return U.T, centroids


def choose_k(X: np.ndarray, k_range=range(8, 20), sample_size: int = 3000):
    idx = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
    Xs = X[idx]
    scores = {}
    for k in k_range:
        print(f"  Evaluating k={k}...")
        U, _ = fuzzy_cmeans(Xs, c=k, m=FUZZY_M, max_iter=80)
        hard = np.argmax(U, axis=1)
        if len(np.unique(hard)) < 2:
            continue
        s = silhouette_score(Xs, hard, sample_size=1000)
        scores[k] = s
        print(f"    silhouette={s:.4f}")
    best_k = max(scores, key=scores.get)
    print(f"Best k={best_k} (silhouette={scores[best_k]:.4f})")
    return best_k, scores


def cluster_corpus(embeddings: np.ndarray, docs, labels, n_clusters=None):
    if Path(CLUSTER_CACHE).exists():
        print("Loading cached cluster results...")
        with open(CLUSTER_CACHE, "rb") as f:
            return pickle.load(f)

    print("Reducing dimensions for clustering...")
    svd, X = fit_svd(embeddings, n_components=64)

    if n_clusters is None:
        print("Selecting optimal k via silhouette score...")
        n_clusters, sil_scores = choose_k(X)
    else:
        sil_scores = {}

    print(f"Running Fuzzy C-Means with k={n_clusters}...")
    U, centroids = fuzzy_cmeans(X, c=n_clusters, m=FUZZY_M, max_iter=MAX_ITER)

    hard_labels = np.argmax(U, axis=1)
    entropy = -np.sum(U * np.log(U + 1e-10), axis=1)

    results = {
        "U": U,
        "centroids": centroids,
        "hard_labels": hard_labels,
        "entropy": entropy,
        "n_clusters": n_clusters,
        "sil_scores": sil_scores,
        "X_reduced": X,
        "svd": svd,
    }

    with open(CLUSTER_CACHE, "wb") as f:
        pickle.dump(results, f)

    return results


def get_memberships_for_embedding(query_embedding: np.ndarray, cluster_results: dict) -> np.ndarray:
    svd = cluster_results["svd"]
    centroids = cluster_results["centroids"]
    m = 2.0

    X = apply_svd(svd, query_embedding)
    dist = cdist(X, centroids, metric="euclidean") ** 2
    dist = np.fmax(dist, 1e-10)
    inv_dist = 1.0 / dist
    U = inv_dist / inv_dist.sum(axis=1, keepdims=True)
    return U[0]


def analyze_clusters(results, docs, labels, top_n=5):
    U = results["U"]
    hard = results["hard_labels"]
    entropy = results["entropy"]
    n_clusters = results["n_clusters"]

    analysis = {}
    for c in range(n_clusters):
        indices = [i for i in range(len(docs)) if hard[i] == c]
        if not indices:
            analysis[c] = {
                "size": 0,
                "top_newsgroup_labels": [],
                "avg_membership": 0.0,
                "representative_docs": [],
            }
            continue

        cluster_docs = [docs[i] for i in indices]
        cluster_labels = [labels[i] for i in indices]
        memberships = U[indices, c]

        label_counts = {}
        for l in cluster_labels:
            label_counts[l] = label_counts.get(l, 0) + 1
        top_labels = sorted(label_counts.items(), key=lambda x: -x[1])[:5]

        top_idx = np.argsort(-memberships)[:top_n]
        representative_docs = [cluster_docs[i][:200] for i in top_idx]

        analysis[c] = {
            "size": len(indices),
            "top_newsgroup_labels": top_labels,
            "avg_membership": float(memberships.mean()),
            "representative_docs": representative_docs,
        }

    boundary_mask = entropy > np.percentile(entropy, 90)
    boundary_cases = [
        {
            "doc": docs[i][:200],
            "top2_clusters": np.argsort(-U[i])[:2].tolist(),
            "top2_memberships": np.sort(U[i])[::-1][:2].tolist(),
            "true_label": labels[i],
        }
        for i in np.where(boundary_mask)[0][:10]
    ]

    return analysis, boundary_cases


def main():
    if not Path("corpus_meta.pkl").exists():
        print("corpus_meta.pkl not found. Run ingest.py first.")
        return

    with open("corpus_meta.pkl", "rb") as f:
        meta = pickle.load(f)

    docs = meta["docs"]
    labels = meta["labels"]
    embeddings = meta["embeddings"]

    results = cluster_corpus(embeddings, docs, labels, n_clusters=N_CLUSTERS)
    analysis, boundary_cases = analyze_clusters(results, docs, labels)

    print("\n=== CLUSTER ANALYSIS ===")
    for c, info in analysis.items():
        if info["size"] == 0:
            print(f"\nCluster {c}: empty")
            continue
        sample = info["representative_docs"][0][:120] if info["representative_docs"] else "(no docs)"
        print(f"\nCluster {c} (size={info['size']}, avg_membership={info['avg_membership']:.3f})")
        print(f"  Top labels: {info['top_newsgroup_labels'][:3]}")
        print(f"  Sample: {sample}...")

    print("\n=== BOUNDARY CASES (high entropy) ===")
    for bc in boundary_cases[:5]:
        print(f"  True label: {bc['true_label']}")
        print(f"  Clusters: {bc['top2_clusters']} Memberships: {[f'{m:.2f}' for m in bc['top2_memberships']]}")
        print(f"  Doc: {bc['doc'][:120]}...")
        print()

    with open("cluster_analysis.json", "w") as f:
        safe_analysis = {
            str(k): {
                "size": v["size"],
                "top_newsgroup_labels": v["top_newsgroup_labels"],
                "avg_membership": v["avg_membership"],
                "representative_docs": v["representative_docs"],
            }
            for k, v in analysis.items()
        }
        json.dump({"clusters": safe_analysis, "boundary_cases": boundary_cases}, f, indent=2)
    print("\nCluster analysis saved to cluster_analysis.json")


if __name__ == "__main__":
    main()
