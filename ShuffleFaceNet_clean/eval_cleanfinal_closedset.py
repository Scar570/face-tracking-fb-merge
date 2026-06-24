# eval_cleanfinal_closedset.py
#
# Non-trivial closed-set identification:
# - Use clean_final_shufflenet_embeddings.npz
# - Pick up to N_ID identities, each with >= 2 images
# - For each identity: 1 gallery image, 1 DIFFERENT query image
# - Evaluate Top-1 / Top-3 / Top-5 accuracy
#   for brute-force cosine and KD-tree.
#
# This is a proper identification test (query != gallery image).

import numpy as np
import time
from collections import defaultdict
from sklearn.neighbors import KDTree

EMB_PATH = "/home/pguha6/clean_final_shufflenet_embeddings.npz"

N_ID = 72                 # target number of identities
MIN_SAMPLES_PER_ID = 2    # require at least 2 images per identity
SEED = 1337


def l2norm(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)


def build_id_split(names):
    """
    Group indices by identity label.
    Return a dict: label -> [indices]
    """
    groups = defaultdict(list)
    for idx, label in enumerate(names):
        groups[str(label)].append(idx)
    return groups


def main():
    data = np.load(EMB_PATH, allow_pickle=True)
    feats = data["features"].astype("float32")   # (N_total, D)
    names = data["names"]                        # (N_total,)
    print(f"[INFO] Loaded embeddings: {feats.shape}")

    # Build label -> indices map
    groups = build_id_split(names)
    print(f"[INFO] Total unique identities: {len(groups)}")

    # Keep only identities with at least MIN_SAMPLES_PER_ID images
    eligible_labels = [lbl for lbl, idxs in groups.items() if len(idxs) >= MIN_SAMPLES_PER_ID]
    print(f"[INFO] Identities with >= {MIN_SAMPLES_PER_ID} images: {len(eligible_labels)}")

    if len(eligible_labels) == 0:
        print("[ERR] No identities have >= 2 images. Cannot run closed-set experiment.")
        return

    # Decide how many IDs to actually use
    n_id_used = min(N_ID, len(eligible_labels))
    print(f"[INFO] Using {n_id_used} identities for closed-set experiment")

    # Sample identities
    rng = np.random.default_rng(SEED)
    chosen_labels = rng.choice(eligible_labels, size=n_id_used, replace=False)

    gallery_idx_list = []
    query_idx_list = []

    for lbl in chosen_labels:
        idxs = groups[lbl]
        idxs = np.array(idxs, dtype=int)

        # choose one gallery and one query index, different
        g_idx = rng.choice(idxs)
        remaining = idxs[idxs != g_idx]
        if len(remaining) == 0:
            # fall back: skip this identity if only one image (shouldn't happen due to filter)
            continue
        q_idx = rng.choice(remaining)

        gallery_idx_list.append(g_idx)
        query_idx_list.append(q_idx)

    gallery_idx_list = np.array(gallery_idx_list, dtype=int)
    query_idx_list = np.array(query_idx_list, dtype=int)

    # If for some reason we lost some IDs, adjust
    n_pairs = len(gallery_idx_list)
    print(f"[INFO] Final number of identity pairs: {n_pairs}")

    gallery_feats = feats[gallery_idx_list]
    gallery_labels = names[gallery_idx_list]

    query_feats = feats[query_idx_list]
    query_labels = names[query_idx_list]

    # Normalize (should already be normalized but safe)
    gallery_feats = l2norm(gallery_feats)
    query_feats = l2norm(query_feats)

    # ---------------------------
    # 1) Brute-force cosine
    # ---------------------------
    print("\n[INFO] Evaluating brute-force cosine search...")
    t0 = time.time()
    sim_matrix = query_feats @ gallery_feats.T      # (Q, G)
    t1 = time.time()
    avg_ms = (t1 - t0) * 1000.0 / n_pairs

    def topk_acc(sim_mat, gallery_labels, query_labels, k):
        correct = 0
        Q = sim_mat.shape[0]
        for i in range(Q):
            # Sort gallery indices by descending similarity
            order = np.argsort(-sim_mat[i])
            topk_idx = order[:k]
            topk_labels = gallery_labels[topk_idx]
            if query_labels[i] in topk_labels:
                correct += 1
        return correct * 100.0 / Q

    top1 = topk_acc(sim_matrix, gallery_labels, query_labels, 1)
    top3 = topk_acc(sim_matrix, gallery_labels, query_labels, 3)
    top5 = topk_acc(sim_matrix, gallery_labels, query_labels, 5)

    print(f"[Brute-force] Top-1: {top1:.2f}%  Top-3: {top3:.2f}%  Top-5: {top5:.2f}%")
    print(f"[Brute-force] Avg query time: {avg_ms:.3f} ms")

    # ---------------------------
    # 2) KD-tree
    # ---------------------------
    print("\n[INFO] Building KD-tree...")
    tree = KDTree(gallery_feats, metric="euclidean")

    print("[INFO] Evaluating KD-tree search...")
    times = []
    top1_c = top3_c = top5_c = 0

    for i in range(n_pairs):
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

    top1_kd = top1_c * 100.0 / n_pairs
    top3_kd = top3_c * 100.0 / n_pairs
    top5_kd = top5_c * 100.0 / n_pairs
    avg_kd_ms = float(np.mean(times)) if times else 0.0

    print(f"[KD-tree] Top-1: {top1_kd:.2f}%  Top-3: {top3_kd:.2f}%  Top-5: {top5_kd:.2f}%")
    print(f"[KD-tree] Avg query time: {avg_kd_ms:.3f} ms")

    print(f"\n[INFO] #identities used = {n_pairs}")


if __name__ == "__main__":
    main()

