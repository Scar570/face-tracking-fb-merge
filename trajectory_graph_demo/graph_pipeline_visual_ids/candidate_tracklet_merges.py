import pandas as pd
import math

# =====================================
# LOAD FILES
# =====================================

tracklets = pd.read_csv("tracklets.csv")

tracking = pd.read_csv("tracking.csv")

# =====================================
# PARAMETERS
# =====================================

MAX_GAP = 40

MAX_DISTANCE = 250

# =====================================
# HELPER FUNCTIONS
# =====================================

def get_center(row):

    cx = (row["l"] + row["r"]) / 2.0

    cy = (row["t"] + row["b"]) / 2.0

    return cx, cy


def euclidean(p1, p2):

    return math.sqrt(

        (p1[0] - p2[0]) ** 2 +

        (p1[1] - p2[1]) ** 2

    )

# =====================================
# BUILD TRACKLET INFORMATION
# =====================================

tracklet_info = {}

for _, t in tracklets.iterrows():

    tracklet_id = int(
        t["tracklet_id"]
    )

    parent_track = int(
        t["parent_track"]
    )

    start_frame = int(
        t["start_frame"]
    )

    end_frame = int(
        t["end_frame"]
    )

    # ---------------------------------
    # FIRST DETECTION
    # ---------------------------------

    start_row = tracking[

        (tracking["track_id"] == parent_track)

        &

        (tracking["frame"] == start_frame)

    ].iloc[0]

    # ---------------------------------
    # LAST DETECTION
    # ---------------------------------

    end_row = tracking[

        (tracking["track_id"] == parent_track)

        &

        (tracking["frame"] == end_frame)

    ].iloc[0]

    tracklet_info[tracklet_id] = {

        "parent_track":
            parent_track,

        "start_frame":
            start_frame,

        "end_frame":
            end_frame,

        "start_center":
            get_center(start_row),

        "end_center":
            get_center(end_row)
    }

# =====================================
# FIND CANDIDATE MERGES
# =====================================

candidates = []

tracklet_ids = sorted(
    tracklet_info.keys()
)

for A in tracklet_ids:

    for B in tracklet_ids:

        if A == B:
            continue

        infoA = tracklet_info[A]

        infoB = tracklet_info[B]

        # ---------------------------------
        # B MUST START AFTER A ENDS
        # ---------------------------------

        if infoB["start_frame"] <= infoA["end_frame"]:

            continue

        # ---------------------------------
        # TEMPORAL GAP
        # ---------------------------------

        gap = (

            infoB["start_frame"]

            -

            infoA["end_frame"]

        )

        if gap > MAX_GAP:

            continue

        # ---------------------------------
        # SPATIAL DISTANCE
        # ---------------------------------

        dist = euclidean(

            infoA["end_center"],

            infoB["start_center"]

        )

        if dist > MAX_DISTANCE:

            continue

        # =================================
        # TEMPORAL SCORE
        # =================================

        temporal_score = (

            1.0 -

            (gap / MAX_GAP)

        )

        # =================================
        # SPATIAL SCORE
        # =================================

        spatial_score = (

            1.0 -

            (dist / MAX_DISTANCE)

        )

        # =================================
        # FINAL MERGE SCORE
        # =================================

        merge_score = (

            0.5 * temporal_score

            +

            0.5 * spatial_score

        )

        # =================================
        # SAVE CANDIDATE
        # =================================

        candidates.append({

            "tracklet_A":
                A,

            "tracklet_B":
                B,

            "parent_A":
                infoA["parent_track"],

            "parent_B":
                infoB["parent_track"],

            "end_frame_A":
                infoA["end_frame"],

            "start_frame_B":
                infoB["start_frame"],

            "gap_frames":
                gap,

            "distance":
                round(dist, 2),

            "temporal_score":
                round(
                    temporal_score,
                    3
                ),

            "spatial_score":
                round(
                    spatial_score,
                    3
                ),

            "merge_score":
                round(
                    merge_score,
                    3
                )
        })

# =====================================
# CREATE DATAFRAME
# =====================================

candidate_df = pd.DataFrame(
    candidates
)

# =====================================
# SORT BY MERGE SCORE
# =====================================

candidate_df = candidate_df.sort_values(

    by="merge_score",

    ascending=False

)

# =====================================
# SAVE
# =====================================

candidate_df.to_csv(

    "candidate_tracklet_merges.csv",

    index=False

)

# =====================================
# REPORT
# =====================================

print(
    "\n[DONE] candidate_tracklet_merges.csv saved\n"
)

print(
    "Total Candidates:",
    len(candidate_df)
)

print(
    "\nTop Candidates:\n"
)

print(
    candidate_df.head(20)
)
