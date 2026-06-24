# eval_seaface_topk.py
#
# Evaluate Top-k identification on a SEAFACE subset (N=72)
# using:
#   - brute-force cosine search
#   - KD-tree (Euclidean on L2-normalized embeddings)
#
# Gallery and query both come from the same random subset of
# clean_final_shufflenet_embeddings.npz

import numpy as np
import time
from sklearn.neighbors import KDTree

EMB_PATH = "/home/pguha6/clean_final_shufflenet_embeddings.npz"
N_SUBSET = 72
SEED = 1337  # for reproducibility


def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def main():
    data = np.load(EMB_PATH, allow_pickle=True)
    feats = data["features"].astype("float32")   # (N_total, D)
    names = data["names"]                        # (N_total,)
    print(f"[INFO] Loaded embeddings: {feats.shape}")

    N_total = feats.shape[0]
    n_used = min(N_SUBSET, N_total)
    print(f"[INFO] Using N = {n_used} for SEAFACE experiment")

    np.random.seed(SEED)
    idx = np.random.choice(N_total, size=n_used, replace=False)

    gallery_feats = feats[idx]
    gallery_labels = names[idx]

    # Use the same subset as query
    query_feats = gallery_feats.copy()
    query_labels = gallery_labels.copy()

    # Ensure L2 normalization (should already be normalized, but this is safe)
    gallery_feats = l2norm(gallery_feats)
    query_feats = l2norm(query_feats)

    # --------------------------------
    # 1) Brute-force cosine search
    # --------------------------------
    print("\n[INFO] Evaluating brute-force cosine search...")
    t0 = time.time()
    # cosine = dot product since vectors are L2-normalized
    sim_matrix = query_feats @ gallery_feats.T  # (Q, G)
    t1 = time.time()

    avg_ms = (t1 - t0) * 1000.0 / n_used

    def topk_acc(sim_mat, gallery_labels, query_labels, k):
        correct = 0
        for i in range(sim_mat.shape[0]):
            order = np.argsort(-sim_mat[i])  # descending similarity
            topk_idx = order[:k]
            topk_labels = gallery_labels[topk_idx]
            if query_labels[i] in topk_labels:
                correct += 1
        return correct * 100.0 / sim_mat.shape[0]

    top1 = topk_acc(sim_matrix, gallery_labels, query_labels, 1)
    top3 = topk_acc(sim_matrix, gallery_labels, query_labels, 3)
    top5 = topk_acc(sim_matrix, gallery_labels, query_labels, 5)

    print(f"[Brute-force] Top-1: {top1:.2f}%  Top-3: {top3:.2f}%  Top-5: {top5:.2f}%")
    print(f"[Brute-force] Avg query time: {avg_ms:.3f} ms")

    # --------------------------------
    # 2) KD-tree search
    # --------------------------------
    print("\n[INFO] Building KD-tree...")
    tree = KDTree(gallery_feats, metric="euclidean")

    print("[INFO] Evaluating KD-tree search...")
    times = []
    top1_c = top3_c = top5_c = 0

    for i in range(n_used):
        q = query_feats[i].reshape(1, -1)
        t0 = time.time()
        dist, ind = tree.query(q, k=5)
        t1 = time.time()
        times.append((t1 - t0) * 1000.0)

        retrieved_labels = gallery_labels[ind[0]]

        if query_labels[i] == retrieved_labels[0]:
            top1_c += 1
        if query_labels[i] in retrieved_labels[:3]:
            top3_c += 1
        if query_labels[i] in retrieved_labels[:5]:
            top5_c += 1

    top1_kd = top1_c * 100.0 / n_used
    top3_kd = top3_c * 100.0 / n_used
    top5_kd = top5_c * 100.0 / n_used
    avg_kd_ms = float(np.mean(times)) if times else 0.0

    print(f"[KD-tree] Top-1: {top1_kd:.2f}%  Top-3: {top3_kd:.2f}%  Top-5: {top5_kd:.2f}%")
    print(f"[KD-tree] Avg query time: {avg_kd_ms:.3f} ms")

    print(f"\n[INFO] N used = {n_used}")


if __name__ == "__main__":
    main()

