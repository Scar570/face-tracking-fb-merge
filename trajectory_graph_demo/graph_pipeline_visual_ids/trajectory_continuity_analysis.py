import pandas as pd
import math

# =====================================
# LOAD FILES
# =====================================

motion = pd.read_csv(
    "tracklet_motion.csv"
)

candidates = pd.read_csv(
    "candidate_tracklet_merges.csv"
)

# =====================================
# LOOKUP
# =====================================

motion_lookup = {}

for _, row in motion.iterrows():

    motion_lookup[
        int(row["tracklet_id"])
    ] = row

# =====================================
# ANALYZE CANDIDATES
# =====================================

results = []

for _, row in candidates.iterrows():

    A = int(row["tracklet_A"])

    B = int(row["tracklet_B"])

    infoA = motion_lookup[A]

    infoB = motion_lookup[B]

    # ---------------------------------
    # POSITION CONTINUITY
    # ---------------------------------

    dx = (
        infoB["start_x"]
        -
        infoA["end_x"]
    )

    dy = (
        infoB["start_y"]
        -
        infoA["end_y"]
    )

    displacement = math.sqrt(
        dx * dx +
        dy * dy
    )

    # ---------------------------------
    # MOTION DIRECTION
    # ---------------------------------

    vxA = infoA["vx"]
    vyA = infoA["vy"]

    vxB = infoB["vx"]
    vyB = infoB["vy"]

    normA = math.sqrt(
        vxA * vxA +
        vyA * vyA
    )

    normB = math.sqrt(
        vxB * vxB +
        vyB * vyB
    )

    if normA > 0 and normB > 0:

        direction_similarity = (

            vxA * vxB +

            vyA * vyB

        ) / (

            normA * normB
        )

    else:

        direction_similarity = 0

    # ---------------------------------
    # SAVE
    # ---------------------------------

    results.append({

        "tracklet_A":
            A,

        "tracklet_B":
            B,

        "merge_score":
            row["merge_score"],

        "dx":
            round(dx, 2),

        "dy":
            round(dy, 2),

        "displacement":
            round(
                displacement,
                2
            ),

        "direction_similarity":
            round(
                direction_similarity,
                3
            )
    })

# =====================================
# SAVE
# =====================================

df = pd.DataFrame(results)

df = df.sort_values(
    by="merge_score",
    ascending=False
)

df.to_csv(
    "trajectory_continuity.csv",
    index=False
)

# =====================================
# REPORT
# =====================================

print(
    "\n[DONE] Saved trajectory_continuity.csv\n"
)

print(df.head(20))
