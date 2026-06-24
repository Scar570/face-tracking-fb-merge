# build_index_cleanfinal.py
#
# Build ShuffleFaceNet embeddings + KDTree for clean_final_merged.
#
# Usage:
#   python3 build_index_cleanfinal.py

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.neighbors import KDTree
from joblib import dump

from core import model  # same as in train.py

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- PATHS ----------------

# Root of your ID-wise dataset
DATA_ROOT = Path("/home/pguha6/clean_final_merged")

# Your best checkpoint (you showed this)
CKPT_PATH = "/home/pguha6/ShuffleFaceNet_clean/model/CASIA_ShuffleFaceNet_20251114_232000/070.ckpt"

# Where to save outputs
OUT_EMB_NPZ = "/home/pguha6/clean_final_shufflenet_embeddings.npz"
OUT_INDEX_CSV = "/home/pguha6/clean_final_shufflenet_index.csv"
OUT_INDEX_JSON = "/home/pguha6/clean_final_shufflenet_index.json"
OUT_TREE = "/home/pguha6/clean_final_shufflenet_kdtree.joblib"

BATCH_SIZE = 64

# --------------------------------------


transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


def emb_hash(vec: np.ndarray) -> str:
    """Stable hash of an embedding vector for dedup etc."""
    return hashlib.sha1(vec.tobytes()).hexdigest()


def list_images(root: Path):
    """
    Expects structure:
        root/
          PERSON1/*.jpg
          PERSON2/*.jpg
    Returns: list of (person_id, rel_path, abs_path)
    """
    records = []
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        person = person_dir.name
        for img_path in sorted(person_dir.glob("*")):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                continue
            rel = img_path.relative_to(root).as_posix()
            records.append((person, rel, img_path))
    return records


def load_model():
    """Build ShuffleFaceNet and load your trained weights."""
    print(f"[INFO] Loading model from {CKPT_PATH}")
    net = model.ShuffleFaceNet()                     # EXACTLY as in train.py
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    net.load_state_dict(ckpt["net_state_dict"])
    net.to(DEVICE)
    net.eval()
    return net


def main():
    print(f"[INFO] Using device: {DEVICE}")
    print(f"[INFO] Dataset root: {DATA_ROOT}")

    records = list_images(DATA_ROOT)
    print(f"[INFO] Found {len(records)} images in clean_final_merged")

    net = load_model()

    embs = []
    names = []
    rel_files = []

    with torch.no_grad():
        batch_imgs = []
        batch_meta = []

        for i, (person, rel, img_path) in enumerate(records, start=1):
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"[WARN] Failed to open {img_path}: {e}")
                continue

            tensor = transform(img)
            batch_imgs.append(tensor)
            batch_meta.append((person, rel))

            if len(batch_imgs) == BATCH_SIZE or i == len(records):
                batch = torch.stack(batch_imgs).to(DEVICE)   # (B, 3, 112, 112)
                feat = net(batch)                            # (B, 128) embedding
                feat = F.normalize(feat, p=2, dim=1)         # L2 normalize
                feat = feat.cpu().numpy()

                for (p_id, r_path), f in zip(batch_meta, feat):
                    embs.append(f)
                    names.append(p_id)
                    rel_files.append(r_path)

                batch_imgs.clear()
                batch_meta.clear()

                if i % 500 == 0:
                    print(f"[INFO] Processed {i}/{len(records)} images")

    embs = np.stack(embs).astype("float32")      # (N, D)
    names = np.array(names)
    rel_files = np.array(rel_files)
    idx = np.arange(1, len(embs) + 1, dtype=np.int32)
    hashes = np.array([emb_hash(v) for v in embs])

    print(f"[INFO] Embedding matrix shape: {embs.shape}")

    # ---- Save NPZ ----
    np.savez(
        OUT_EMB_NPZ,
        features=embs,
        names=names,
        files=rel_files,
        hashes=hashes,
        index=idx,
    )
    print(f"[OK] Saved embeddings to {OUT_EMB_NPZ}")

    # ---- Save CSV & JSON index ----
    rows = []
    for i, (name, rel, h) in enumerate(zip(names, rel_files, hashes), start=1):
        rows.append({
            "Index": i,
            "Person": name,
            "RelPath": rel,
            "Hash": h,
        })

    with open(OUT_INDEX_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Index", "Person", "RelPath", "Hash"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Saved CSV index to {OUT_INDEX_CSV}")

    with open(OUT_INDEX_JSON, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[OK] Saved JSON index to {OUT_INDEX_JSON}")

    # ---- Build KDTree (L2 on normalized == cosine) ----
    tree = KDTree(embs, metric="euclidean")
    dump(tree, OUT_TREE)
    print(f"[OK] Saved KDTree to {OUT_TREE}")


if __name__ == "__main__":
    main()

