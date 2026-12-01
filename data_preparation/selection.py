import random

import numpy as np
import torch

from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from data_preparation.sam3 import extract_sam3_embedding_batch

DEFAULT_EMBED_BATCH_SIZE = 32
_TSNE_MIN_SAMPLES = 24


def _embed_candidates(candidates, processor, model, device, text_prompt,
                      embed_batch_size, tag):
    n = len(candidates)
    print(f"    [{tag}] Extracting {n} embeddings …")
    crops = [c["crop"] for c in candidates]
    embeddings = []
    for i in range(0, n, embed_batch_size):
        batch = crops[i:i + embed_batch_size]
        embeddings.extend(list(extract_sam3_embedding_batch(
            batch, processor, model, device, text_prompt=text_prompt)))
        print(f"      {min(i + embed_batch_size, n)}/{n} done")
    return np.stack(embeddings)


def _pick_closest_to_centroids(candidates, X, labels, centroids, k):
    selected = []
    for cid in range(k):
        idxs = np.where(labels == cid)[0]
        if len(idxs) == 0:
            continue
        d = np.linalg.norm(X[idxs] - centroids[cid], axis=1)
        selected.append(candidates[int(idxs[np.argmin(d)])])
    return selected


def select_via_clustering(candidates, limit, processor, model, device, seed=42,
                          text_prompt="bee", embed_batch_size=DEFAULT_EMBED_BATCH_SIZE):
    n = len(candidates)
    k = min(limit, n)
    if n == 0:
        return []
    if n <= k:
        return list(candidates)

    X = _embed_candidates(candidates, processor, model, device, text_prompt,
                          embed_batch_size, "Cluster")
    print(f"    [Cluster] K-Means K={k} …")
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    labels = kmeans.fit_predict(X)
    return _pick_closest_to_centroids(candidates, X, labels, kmeans.cluster_centers_, k)


def select_via_tsne_clustering(candidates, limit, processor, model, device, seed=42,
                               text_prompt="bee", embed_batch_size=DEFAULT_EMBED_BATCH_SIZE):
    n = len(candidates)
    k = min(limit, n)
    if n == 0:
        return []
    if n <= k:
        print(f"    [t-SNE+Cluster] n={n} ≤ k={k} — keeping all candidates")
        return list(candidates)

    X = _embed_candidates(candidates, processor, model, device, text_prompt,
                          embed_batch_size, "t-SNE+Cluster")

    if n <= _TSNE_MIN_SAMPLES:
        print(f"    [t-SNE+Cluster] n={n} too small for t-SNE — plain K-Means on raw embeddings")
        X_cluster = X
    else:
        perplexity = min(30, n - 1)
        print(f"    [t-SNE+Cluster] {X.shape} → 2D (perplexity={perplexity}) …")
        X_cluster = TSNE(n_components=2, random_state=seed,
                         perplexity=perplexity, init="pca").fit_transform(X)

    print(f"    [t-SNE+Cluster] K-Means K={k} …")
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    labels = kmeans.fit_predict(X_cluster)
    return _pick_closest_to_centroids(candidates, X_cluster, labels,
                                      kmeans.cluster_centers_, k)


def select_via_fps(candidates, limit, processor, model, device, seed=42,
                   text_prompt="bee", embed_batch_size=DEFAULT_EMBED_BATCH_SIZE):
    n = len(candidates)
    k = min(limit, n)
    if n == 0:
        return []
    if k >= n:
        print(f"    [FPS] n={n} ≤ k={k} — keeping all candidates")
        return list(candidates)

    X = _embed_candidates(candidates, processor, model, device, text_prompt,
                          embed_batch_size, "FPS")

    scores = np.array([c["score"] for c in candidates], dtype=np.float64)
    start = int(np.argmax(scores))
    selected_idx = [start]
    min_dist = np.linalg.norm(X - X[start], axis=1)
    min_dist[start] = -1

    print(f"    [FPS] Greedily selecting {k} of {n} (seed point idx={start}) …")
    for _ in range(1, k):
        nxt = int(np.argmax(min_dist))
        selected_idx.append(nxt)
        min_dist = np.minimum(min_dist, np.linalg.norm(X - X[nxt], axis=1))
        min_dist[nxt] = -1

    return [candidates[i] for i in selected_idx]


def select_via_random(candidates, limit, seed=42):
    rng = random.Random(seed)
    k = min(limit, len(candidates))
    print(f"    [Random] Selecting {k}/{len(candidates)} (seed={seed})")
    return rng.sample(candidates, k)


def select_via_weighted_random(candidates, limit, seed=42):
    rng = np.random.default_rng(seed)
    k = min(limit, len(candidates))
    scores = np.array([c["score"] for c in candidates], dtype=np.float64)
    probs = scores / scores.sum() if scores.sum() > 0 else None
    print(f"    [WeightedRandom] Selecting {k}/{len(candidates)} (seed={seed})")
    idx = rng.choice(len(candidates), size=k, replace=False, p=probs)
    return [candidates[i] for i in idx]


def select_candidates(candidates, limit, method, processor, model, device,
                      seed=42, text_prompt="bee",
                      embed_batch_size=DEFAULT_EMBED_BATCH_SIZE):
    emb_kw = dict(text_prompt=text_prompt, embed_batch_size=embed_batch_size)
    if method == "kmeans":
        return select_via_clustering(candidates, limit, processor, model, device, seed=seed, **emb_kw)
    if method == "tsne_kmeans":
        return select_via_tsne_clustering(candidates, limit, processor, model, device, seed=seed, **emb_kw)
    if method == "fps":
        return select_via_fps(candidates, limit, processor, model, device, seed=seed, **emb_kw)
    if method == "random":
        return select_via_random(candidates, limit, seed=seed)
    if method == "weighted_random":
        return select_via_weighted_random(candidates, limit, seed=seed)
    raise ValueError(f"Unknown selection method: {method}")