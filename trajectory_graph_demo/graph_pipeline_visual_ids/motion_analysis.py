import pandas as pd
import math

# =====================================
# LOAD FILES
# =====================================

tracklets = pd.read_csv("tracklets.csv")

tracking = pd.read_csv("tracking.csv")

# =====================================
# HELPER
# =====================================

def center(row):

    cx = (row["l"] + row["r"]) / 2.0

    cy = (row["t"] + row["b"]) / 2.0

    return cx, cy

# =====================================
# PROCESS TRACKLETS
# =====================================

results = []

for _, t in tracklets.iterrows():

    tracklet_id = int(t["tracklet_id"])

    parent_track = int(t["parent_track"])

    start_frame = int(t["start_frame"])

    end_frame = int(t["end_frame"])

    # ---------------------------------
    # START ROW
    # ---------------------------------

    start_row = tracking[
        (tracking["track_id"] == parent_track)
        &
        (tracking["frame"] == start_frame)
    ].iloc[0]

    # ---------------------------------
    # END ROW
    # ---------------------------------

    end_row = tracking[
        (tracking["track_id"] == parent_track)
        &
        (tracking["frame"] == end_frame)
    ].iloc[0]

    # ---------------------------------
    # CENTERS
    # ---------------------------------

    start_x, start_y = center(start_row)

    end_x, end_y = center(end_row)

    # ---------------------------------
    # DURATION
    # ---------------------------------

    duration = max(
        1,
        end_frame - start_frame
    )

    # ---------------------------------
    # VELOCITY
    # ---------------------------------

    vx = (
        end_x - start_x
    ) / duration

    vy = (
        end_y - start_y
    ) / duration

    speed = math.sqrt(
        vx * vx +
        vy * vy
    )

    # ---------------------------------
    # SAVE
    # ---------------------------------

    results.append({

        "tracklet_id":
            tracklet_id,

        "parent_track":
            parent_track,

        "start_frame":
            start_frame,

        "end_frame":
            end_frame,

        "start_x":
            round(start_x, 2),

        "start_y":
            round(start_y, 2),

        "end_x":
            round(end_x, 2),

        "end_y":
            round(end_y, 2),

        "vx":
            round(vx, 3),

        "vy":
            round(vy, 3),

        "speed":
            round(speed, 3)
    })

# =====================================
# SAVE
# =====================================

df = pd.DataFrame(results)

df.to_csv(
    "tracklet_motion.csv",
    index=False
)

print(
    "\n[DONE] Saved tracklet_motion.csv\n"
)

print(df)
