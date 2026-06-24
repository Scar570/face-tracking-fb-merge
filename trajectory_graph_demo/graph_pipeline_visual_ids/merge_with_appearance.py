import pandas as pd

# =====================================
# LOAD FILES
# =====================================

geom = pd.read_csv(
    "candidate_tracklet_merges.csv"
)

app = pd.read_csv(
    "appearance_similarity.csv"
)

# =====================================
# MERGE
# =====================================

df = pd.merge(

    geom,

    app[[
        "tracklet_A",
        "tracklet_B",
        "appearance_similarity"
    ]],

    on=[
        "tracklet_A",
        "tracklet_B"
    ],

    how="left"
)

# =====================================
# FILL MISSING
# =====================================

df["appearance_similarity"] = (
    df["appearance_similarity"]
    .fillna(0)
)

# =====================================
# FINAL SCORE
# =====================================

GEOMETRY_WEIGHT = 0.8

APPEARANCE_WEIGHT = 0.2

df["final_score"] = (

    GEOMETRY_WEIGHT
    *
    df["merge_score"]

    +

    APPEARANCE_WEIGHT
    *
    df["appearance_similarity"]
)

# =====================================
# SORT
# =====================================

df = df.sort_values(

    by="final_score",

    ascending=False
)

# =====================================
# ROUNDING
# =====================================

df["final_score"] = (
    df["final_score"]
    .round(4)
)

# =====================================
# SAVE
# =====================================

df.to_csv(

    "candidate_tracklet_merges_v2.csv",

    index=False
)

# =====================================
# REPORT
# =====================================

print()

print(
    "[DONE] Saved "
    "candidate_tracklet_merges_v2.csv"
)

print()

print(
    df[
        [
            "tracklet_A",
            "tracklet_B",
            "merge_score",
            "appearance_similarity",
            "final_score"
        ]
    ]
    .head(30)
)
