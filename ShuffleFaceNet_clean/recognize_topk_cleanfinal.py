# recognize_topk_cleanfinal.py
#
# Usage:
#   python3 recognize_topk_cleanfinal.py /path/to/query.jpg

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
from joblib import load

from core import model  # same as train.py

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOPK = 5

CKPT_PATH = "/home/pguha6/ShuffleFaceNet_clean/model/CASIA_ShuffleFaceNet_20251114_232000/070.ckpt"

EMB_PATH = Path("/home/pguha6/clean_final_shufflenet_embeddings.npz")
TREE_PATH = Path("/home/pguha6/clean_final_shufflenet_kdtree.joblib")
DATA_ROOT = Path("/home/pguha6/clean_final_merged")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


def load_model():
    print(f"[INFO] Loading model from {CKPT_PATH}")
    net = model.ShuffleFaceNet()
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    net.load_state_dict(ckpt["net_state_dict"])
    net.to(DEVICE)
    net.eval()
    return net


def extract_embedding(net, img_path: Path) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)   # (1, 3, 112, 112)
    with torch.no_grad():
        feat = net(x)                            # (1, 128)
        feat = F.normalize(feat, p=2, dim=1)
    return feat.cpu().numpy().reshape(-1)        # (128,)


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 recognize_topk_cleanfinal.py /path/to/query.jpg")
        sys.exit(1)

    query_path = Path(sys.argv[1])
    if not query_path.is_file():
        print(f"[ERR] Query image not found: {query_path}")
        sys.exit(1)

    print(f"[INFO] Using device: {DEVICE}")
    net = load_model()

    data = np.load(EMB_PATH, allow_pickle=True)
    gallery_feats = data["features"].astype("float32")   # (N, D)
    gallery_names = data["names"]
    gallery_files = data["files"]

    print(f"[INFO] Loaded gallery embeddings: {gallery_feats.shape[0]} images")

    # ---- Brute-force cosine similarity (dot on normalized vectors) ----
    q = extract_embedding(net, query_path)               # (D,)
    sims = gallery_feats @ q                             # (N,)
    topk_idx = np.argsort(-sims)[:TOPK]

    print("\n[Brute-force cosine] Top-{} results:".format(TOPK))
    for rank, idx in enumerate(topk_idx, start=1):
        name = str(gallery_names[idx])
        rel = str(gallery_files[idx])
        sim = float(sims[idx])
        print(f"  #{rank}: {name:20s}  sim={sim:.4f}  file={rel}")

    # ---- KD-tree search (already built) ----
    try:
        tree = load(TREE_PATH)
        dist, ind = tree.query(q.reshape(1, -1), k=TOPK)
        print("\n[KD-tree euclidean] Top-{} results:".format(TOPK))
        for rank, (d, idx) in enumerate(zip(dist[0], ind[0]), start=1):
            name = str(gallery_names[idx])
            rel = str(gallery_files[idx])
            print(f"  #{rank}: {name:20s}  dist={float(d):.4f}  file={rel}")
    except Exception as e:
        print(f"[WARN] KD-tree not used: {e}")


if __name__ == "__main__":
    main()

