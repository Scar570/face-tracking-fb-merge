import pandas as pd
import numpy as np

from collections import defaultdict

from scipy.optimize import linear_sum_assignment

# =========================================
# LOAD CSV FILES
# =========================================

fwd = pd.read_csv("tracks_fwd.csv")

bwd = pd.read_csv("tracks_bwd_rev.csv")

# =========================================
# IOA FUNCTION
# =========================================

def compute_ioa(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)

    intersection = inter_w * inter_h

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])

    if areaA <= 0:
        return 0

    return intersection / areaA

# =========================================
# GROUP BY FRAME
# =========================================

fwd_frames = defaultdict(list)

bwd_frames = defaultdict(list)

for _, row in fwd.iterrows():

    fwd_frames[row["frame"]].append(row)

for _, row in bwd.iterrows():

    bwd_frames[row["frame"]].append(row)

# =========================================
# MATCHING
# =========================================

matches = []

IOA_THRESHOLD = 0.3

common_frames = sorted(set(fwd_frames.keys()) &
                       set(bwd_frames.keys()))

for frame in common_frames:

    fwd_rows = fwd_frames[frame]

    bwd_rows = bwd_frames[frame]

    if len(fwd_rows) == 0 or len(bwd_rows) == 0:
        continue

    # -------------------------------------
    # BUILD COST MATRIX
    # -------------------------------------

    cost_matrix = np.ones((len(fwd_rows),
                           len(bwd_rows)))

    for i, fr in enumerate(fwd_rows):

        fbox = [fr["l"], fr["t"],
                fr["r"], fr["b"]]

        for j, br in enumerate(bwd_rows):

            bbox = [br["l"], br["t"],
                    br["r"], br["b"]]

            ioa = compute_ioa(fbox, bbox)

            # Hungarian minimizes cost
            cost_matrix[i, j] = 1 - ioa

    # -------------------------------------
    # HUNGARIAN ASSIGNMENT
    # -------------------------------------

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # -------------------------------------
    # SAVE VALID MATCHES
    # -------------------------------------

    for r, c in zip(row_ind, col_ind):

        ioa = 1 - cost_matrix[r, c]

        if ioa < IOA_THRESHOLD:
            continue

        fr = fwd_rows[r]

        br = bwd_rows[c]

        matches.append({

            "frame": frame,

            "forward_id": int(fr["track_id"]),

            "backward_id": int(br["track_id"]),

            "ioa": round(ioa, 3)
        })

# =========================================
# SAVE
# =========================================

matches_df = pd.DataFrame(matches)

matches_df.to_csv("fwd_bwd_matches.csv",
                  index=False)

print("\n[DONE] Saved fwd_bwd_matches.csv\n")

print(matches_df.head(20))
