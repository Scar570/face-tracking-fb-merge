import json
import pandas as pd

# =====================================
# LOAD GRAPH
# =====================================

with open(
    "graph_bidirectional.json",
    "r"
) as f:

    graph = json.load(f)

# =====================================
# GROUP NODES BY TRACKLET
# =====================================

tracklets = pd.read_csv(
    "tracklets.csv"
)

results = []

# =====================================
# PROCESS EACH TRACKLET
# =====================================

for _, row in tracklets.iterrows():

    tracklet_id = int(
        row["tracklet_id"]
    )

    parent_track = int(
        row["parent_track"]
    )

    start_frame = int(
        row["start_frame"]
    )

    end_frame = int(
        row["end_frame"]
    )

    # ---------------------------------
    # NODES INSIDE TRACKLET
    # ---------------------------------

    nodes = []

    for node in graph["nodes"]:

        if int(node["track_id"]) != parent_track:
            continue

        frame = int(node["frame"])

        if frame < start_frame:
            continue

        if frame > end_frame:
            continue

        nodes.append(node)

    if len(nodes) == 0:
        continue

    # ---------------------------------
    # SORT BY FRAME
    # ---------------------------------

    nodes = sorted(
        nodes,
        key=lambda x: int(
            x["frame"]
        )
    )

    # ---------------------------------
    # REPRESENTATIVE = MIDDLE NODE
    # ---------------------------------

    mid_idx = len(nodes) // 2

    rep = nodes[mid_idx]

    results.append({

        "tracklet_id":
            tracklet_id,

        "parent_track":
            parent_track,

        "start_frame":
            start_frame,

        "end_frame":
            end_frame,

        "rep_frame":
            int(
                rep["frame"]
            ),

        "image":
            rep["image"]
    })

# =====================================
# SAVE
# =====================================

df = pd.DataFrame(
    results
)

df.to_csv(
    "tracklet_representatives.csv",
    index=False
)

print(
    "\n[DONE] Saved tracklet_representatives.csv\n"
)

print(df)
