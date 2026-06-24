import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# =====================================
# PATHS
# =====================================

SHUFFLE_ROOT = Path("/home/pguha6/ShuffleFaceNet_clean")

sys.path.append(str(SHUFFLE_ROOT))

from core import model as shufflenet_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SHUFFLE_CKPT = Path(
    "/home/pguha6/ShuffleFaceNet_clean/model/"
    "CASIA_ShuffleFaceNet_20251114_232000/070.ckpt"
)

# =====================================
# TRANSFORM
# =====================================

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5]*3,
        std=[0.5]*3
    )
])

# =====================================
# LOAD MODEL
# =====================================

def load_shufflenet():

    net = shufflenet_model.ShuffleFaceNet()

    ckpt = torch.load(
        SHUFFLE_CKPT,
        map_location=DEVICE
    )

    net.load_state_dict(
        ckpt["net_state_dict"]
    )

    net = net.to(DEVICE)

    net.eval()

    return net

# =====================================
# EMBEDDING
# =====================================

def embed_face(model, image_path):

    img = cv2.imread(image_path)

    if img is None:

        raise RuntimeError(
            f"Cannot read {image_path}"
        )

    pil = Image.fromarray(
        cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
    )

    x = transform(pil)

    x = x.unsqueeze(0)

    x = x.to(DEVICE)

    with torch.no_grad():

        feat = model(x)

        feat = F.normalize(
            feat,
            p=2,
            dim=1
        )

    return feat.squeeze(0) \
               .cpu() \
               .numpy() \
               .astype(np.float32)

# =====================================
# COSINE
# =====================================

def cosine_similarity(a, b):

    return float(
        np.dot(a, b)
    )

# =====================================
# LOAD FILES
# =====================================

reps = pd.read_csv(
    "tracklet_representatives.csv"
)

candidates = pd.read_csv(
    "candidate_tracklet_merges.csv"
)

# =====================================
# LOAD MODEL
# =====================================

print("\nLoading ShuffleFaceNet...\n")

model = load_shufflenet()

# =====================================
# EMBEDDINGS
# =====================================

embeddings = {}

for _, row in reps.iterrows():

    tid = int(
        row["tracklet_id"]
    )

    image_path = row["image"]

    emb = embed_face(
        model,
        image_path
    )

    embeddings[tid] = emb

# =====================================
# SIMILARITIES
# =====================================

results = []

for _, row in candidates.iterrows():

    A = int(
        row["tracklet_A"]
    )

    B = int(
        row["tracklet_B"]
    )

    sim = cosine_similarity(
        embeddings[A],
        embeddings[B]
    )

    results.append({

        "tracklet_A": A,

        "tracklet_B": B,

        "merge_score":
            row["merge_score"],

        "appearance_similarity":
            round(sim, 4)
    })

# =====================================
# SAVE
# =====================================

df = pd.DataFrame(results)

df = df.sort_values(
    "appearance_similarity",
    ascending=False
)

df.to_csv(
    "appearance_similarity.csv",
    index=False
)

print(
    "\n[DONE] appearance_similarity.csv saved\n"
)

print(df.head(30))
