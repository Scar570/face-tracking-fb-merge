# eval_pca_ablation.py
#
# PCA ablation for embedding dimensionality:
#   - Loads clean_final_shufflenet_embeddings.npz (128-D)
#   - Reduces to [64, 32, 16, 8] dimensions using PCA
#   - Evaluates closed-set Top-k (same protocol as earlier)
#   - Prints results for thesis table

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KDTree
from collections import defaultdict
import time

EMB_PATH = "/home/pguha6/clean_final_shufflenet_embeddings.npz"

TARGET_DIMS = [64, 32, 16, 8]
SEED = 1337
N_ID = 72
MIN_SAMPLES_PER_ID = 2

def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)

def build_id_split(names):
    groups = defaultdict(list)
    for idx, lbl in enumerate(names):
        groups[str(lbl)].append(idx)
    return groups

def closed_set_eval(feats, names, dims, seed=SEED):
    print(f"\n[INFO] === Evaluating PCA → {dims}-D ===")
    
    # Step 1: PCA
    pca = PCA(n_components=dims, random_state=seed)
    feats_pca = pca.fit_transform(feats)

    explained = np.sum(pca.explained_variance_ratio_) * 100.0

    # Step 2: closed-set identity splitting
    groups = build_id_split(names)
    eligible = [lbl for lbl, idxs in groups.items() if len(idxs) >= MIN_SAMPLES_PER_ID]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, size=min(N_ID, len(eligible)), replace=False)

    gallery_idx = []
    query_idx = []

    for lbl in chosen:
        idxs = np.array(groups[lbl])
        g = rng.choice(idxs)
        rest = idxs[idxs != g]
        q = rng.choice(rest)
        gallery_idx.append(g)
        query_idx.append(q)

    gallery_idx = np.array(gallery_idx)
    query_idx = np.array(query_idx)

    G = l2norm(feats_pca[gallery_idx])
    Q = l2norm(feats_pca[query_idx])

    G_labels = names[gallery_idx]
    Q_labels = names[query_idx]

    # -------------------------
    # Brute-force cosine Top-k
    # -------------------------
    sim = Q @ G.T

    def topk(sim, k):
        correct = 0
        for i in range(sim.shape[0]):
            order = np.argsort(-sim[i])
            topk_idx = order[:k]
            if Q_labels[i] in G_labels[topk_idx]:
                correct += 1
        return correct * 100.0 / len(Q_labels)

    t1 = topk(sim, 1)
    t3 = topk(sim, 3)
    t5 = topk(sim, 5)

    print(f"[RESULT] {dims}-D | ExplainedVar={explained:.2f}% | Top-1={t1:.2f}% | Top-3={t3:.2f}% | Top-5={t5:.2f}%")

    return explained, t1, t3, t5


def main():
    print("[INFO] Loading 128-D embeddings...")
    data = np.load(EMB_PATH, allow_pickle=True)
    feats = data["features"].astype("float32")
    names = data["names"]

    results = []

    for d in TARGET_DIMS:
        explained, t1, t3, t5 = closed_set_eval(feats, names, d)
        results.append((d, explained, t1, t3, t5))

    print("\n\n=== Final Table (copy this to LaTeX) ===")
    for (d, e, t1, t3, t5) in results:
        print(f"{d}-D & {e:.2f} & {t1:.2f} & {t3:.2f} & {t5:.2f} \\\\")


if __name__ == "__main__":
    main()

