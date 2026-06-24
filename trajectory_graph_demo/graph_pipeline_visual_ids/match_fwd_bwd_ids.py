import pandas as pd
import numpy as np

from collections import defaultdict

from scipy.optimize import linear_sum_assignment

# =========================================
# LOAD CSV FILES
# =========================================

fwd = pd.read_csv("tracking.csv")

bwd = pd.read_csv("tracks_bwd_rev.csv")

# =========================================
# OVERLAP FUNCTIONS
# =========================================

def compute_ioa(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)

    intersection = inter_w * inter_h

    areaA = (boxA[2] - boxA[0]) * \
            (boxA[3] - boxA[1])

    if areaA <= 0:
        return 0.0

    return intersection / areaA


def compute_reverse_ioa(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)

    intersection = inter_w * inter_h

    areaB = (boxB[2] - boxB[0]) * \
            (boxB[3] - boxB[1])

    if areaB <= 0:
        return 0.0

    return intersection / areaB


# =========================================
# GROUP BY FRAME
# =========================================

fwd_frames = defaultdict(list)

bwd_frames = defaultdict(list)

for _, row in fwd.iterrows():

    fwd_frames[int(row["frame"])].append(row)

for _, row in bwd.iterrows():

    bwd_frames[int(row["frame"])].append(row)

# =========================================
# SETTINGS
# =========================================

IOA_THRESHOLD = 0.30

# =========================================
# OUTPUT CONTAINERS
# =========================================

matches = []

ambiguity_events = []

theta_phi_summary = []

# =========================================
# PROCESS EACH FRAME
# =========================================

common_frames = sorted(
    set(fwd_frames.keys()) &
    set(bwd_frames.keys())
)

for frame in common_frames:

    fwd_rows = fwd_frames[frame]

    bwd_rows = bwd_frames[frame]

    if len(fwd_rows) == 0:
        continue

    if len(bwd_rows) == 0:
        continue

    # =====================================
    # COST MATRIX FOR HUNGARIAN
    # =====================================

    cost_matrix = np.ones(
        (
            len(fwd_rows),
            len(bwd_rows)
        )
    )

    theta_matrix = np.zeros(
        (
            len(fwd_rows),
            len(bwd_rows)
        )
    )

    phi_matrix = np.zeros(
        (
            len(fwd_rows),
            len(bwd_rows)
        )
    )

    # =====================================
    # COMPUTE OVERLAPS
    # =====================================

    for i, fr in enumerate(fwd_rows):

        fbox = [
            fr["l"],
            fr["t"],
            fr["r"],
            fr["b"]
        ]

        for j, br in enumerate(bwd_rows):

            bbox = [
                br["l"],
                br["t"],
                br["r"],
                br["b"]
            ]

            theta = compute_ioa(
                fbox,
                bbox
            )

            phi = compute_reverse_ioa(
                fbox,
                bbox
            )

            cost_matrix[i, j] = 1 - theta

            if theta >= IOA_THRESHOLD:
                theta_matrix[i, j] = 1

            if phi >= IOA_THRESHOLD:
                phi_matrix[i, j] = 1

    # =====================================
    # THETA AMBIGUITY
    # =====================================

    theta_col_sum = theta_matrix.sum(axis=0)

    for j, val in enumerate(theta_col_sum):

        if val > 1:

            involved = np.where(
                theta_matrix[:, j] == 1
            )[0]

            for idx in involved:

                ambiguity_events.append({

                    "frame": frame,

                    "forward_id":
                    int(
                        fwd_rows[idx]["track_id"]
                    ),

                    "type":
                    "theta_many_to_one"
                })

    theta_row_sum = theta_matrix.sum(axis=1)

    for i, val in enumerate(theta_row_sum):

        if val > 1:

            ambiguity_events.append({

                "frame": frame,

                "forward_id":
                int(
                    fwd_rows[i]["track_id"]
                ),

                "type":
                "theta_one_to_many"
            })

    # =====================================
    # PHI AMBIGUITY
    # =====================================

    phi_col_sum = phi_matrix.sum(axis=0)

    for j, val in enumerate(phi_col_sum):

        if val > 1:

            involved = np.where(
                phi_matrix[:, j] == 1
            )[0]

            for idx in involved:

                ambiguity_events.append({

                    "frame": frame,

                    "forward_id":
                    int(
                        fwd_rows[idx]["track_id"]
                    ),

                    "type":
                    "phi_many_to_one"
                })

    phi_row_sum = phi_matrix.sum(axis=1)

    for i, val in enumerate(phi_row_sum):

        if val > 1:

            ambiguity_events.append({

                "frame": frame,

                "forward_id":
                int(
                    fwd_rows[i]["track_id"]
                ),

                "type":
                "phi_one_to_many"
            })

    # =====================================
    # SAVE SUMMARY
    # =====================================

    theta_m2o = int(
        (theta_col_sum > 1).sum()
    )

    theta_o2m = int(
        (theta_row_sum > 1).sum()
    )

    phi_m2o = int(
        (phi_col_sum > 1).sum()
    )

    phi_o2m = int(
        (phi_row_sum > 1).sum()
    )

    if (
        theta_m2o > 0 or
        theta_o2m > 0 or
        phi_m2o > 0 or
        phi_o2m > 0
    ):

        print(
            f"\nFRAME {frame}"
        )

        print(
            f"Theta Many->One : {theta_m2o}"
        )

        print(
            f"Theta One->Many : {theta_o2m}"
        )

        print(
            f"Phi   Many->One : {phi_m2o}"
        )

        print(
            f"Phi   One->Many : {phi_o2m}"
        )

        theta_phi_summary.append({

            "frame": frame,

            "theta_many_to_one":
            theta_m2o,

            "theta_one_to_many":
            theta_o2m,

            "phi_many_to_one":
            phi_m2o,

            "phi_one_to_many":
            phi_o2m
        })

    # =====================================
    # HUNGARIAN ASSIGNMENT
    # =====================================

    row_ind, col_ind = linear_sum_assignment(
        cost_matrix
    )

    for r, c in zip(
        row_ind,
        col_ind
    ):

        ioa = 1 - cost_matrix[r, c]

        if ioa < IOA_THRESHOLD:
            continue

        fr = fwd_rows[r]

        br = bwd_rows[c]

        matches.append({

            "frame":
            frame,

            "forward_id":
            int(fr["track_id"]),

            "backward_id":
            int(br["track_id"]),

            "ioa":
            round(ioa, 3)
        })

# =========================================
# SAVE FILES
# =========================================

pd.DataFrame(matches).to_csv(
    "fwd_bwd_matches.csv",
    index=False
)

pd.DataFrame(
    ambiguity_events
).to_csv(
    "ambiguity_events.csv",
    index=False
)

pd.DataFrame(
    theta_phi_summary
).to_csv(
    "theta_phi_summary.csv",
    index=False
)

# =========================================
# DONE
# =========================================

print("\n[DONE] Saved fwd_bwd_matches.csv")
print("[DONE] Saved ambiguity_events.csv")
print("[DONE] Saved theta_phi_summary.csv")
print(
    "\nTotal ambiguity events:",
    len(ambiguity_events)
)
