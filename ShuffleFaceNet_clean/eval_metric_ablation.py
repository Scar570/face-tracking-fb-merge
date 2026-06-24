# eval_metric_ablation.py
#
# Ablation of similarity / distance metrics for closed-set identification.
# Uses the same protocol as eval_cleanfinal_closedset.py, but recomputes
# Top-k accuracy under different metrics WITHOUT retraining.

import numpy as np
from collections import defaultdict
from sklearn.neighbors import KDTree
import time

EMB_PATH = "/home/pguha6/clean_final_shufflenet_embeddings.npz"

N_ID = 72
MIN_SAMPLES_PER_ID = 2
SEED = 1337

def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)

def build_id_split(names):
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[str(name)].append(i)
    return groups

def make_closed_set(feats, names):
    groups = build_id_split(names)
    eligible = [lbl for lbl in groups if len(groups[lbl]) >= MIN_SAMPLES_PER_ID]
    rng = np.random.default_rng(SEED)

    chosen = rng.choice(eligible, size=min(N_ID, len(eligible)), replace=False)

    G_idx, Q_idx = [], []
    for lbl in chosen:
        idxs = np.array(groups[lbl])
        g = rng.choice(idxs)
        rest = idxs[idxs != g]
        q = rng.choice(rest)
        G_idx.append(g)
        Q_idx.append(q)

    return np.array(G_idx), np.array(Q_idx)

def topk_accuracy(scores, G_labels, Q_labels, k):
    correct = 0
    for i in range(scores.shape[0]):
        order = np.argsort(scores[i])   # lower = better (for distances)
        topk = G_labels[order[:k]]
        if Q_labels[i] in topk:
            correct += 1
    return correct * 100.0 / len(Q_labels)

def main():
    print("[INFO] Loading embeddings...")
    data = np.load(EMB_PATH, allow_pickle=True)
    feats = data["features"].astype("float32")
    names = data["names"]

    # build closed-set gallery/query
    G_idx, Q_idx = make_closed_set(feats, names)
    G = feats[G_idx]
    Q = feats[Q_idx]
    G_labels = names[G_idx]
    Q_labels = names[Q_idx]

    # L2-normalized versions for cosine / dot-product
    G_norm = l2norm(G)
    Q_norm = l2norm(Q)

    results = []

    # ===== Cosine Similarity =====
    sim = Q_norm @ G_norm.T
    # convert similarity → distance so that lower = better
    dist = -sim
    t1 = topk_accuracy(dist, G_labels, Q_labels, 1)
    results.append(("Cosine similarity", t1))

    # ===== Euclidean Distance =====
    dist = np.sqrt(
        ((Q[:, None, :] - G[None, :, :]) ** 2).sum(axis=2)
    )
    t1 = topk_accuracy(dist, G_labels, Q_labels, 1)
    results.append(("Euclidean (L2)", t1))

    # ===== Manhattan (L1) =====
    dist = np.abs(Q[:, None, :] - G[None, :, :]).sum(axis=2)
    t1 = topk_accuracy(dist, G_labels, Q_labels, 1)
    results.append(("Manhattan (L1)", t1))

    # ===== Dot Product =====
    # higher is better → convert to distance
    sim = Q_norm @ G_norm.T
    dist = -sim
    t1 = topk_accuracy(dist, G_labels, Q_labels, 1)
    results.append(("Dot product", t1))

    print("\n=== Top-1 Accuracy by Metric ===")
    for name, t1 in results:
        print(f"{name:20s} : {t1:.2f}%")

    print("\n=== LaTeX Table Rows ===")
    for name, t1 in results:
        print(f"{name} & {t1:.2f} \\\\")

if __name__ == "__main__":
    main()

