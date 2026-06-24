import pandas as pd

# =====================================
# LOAD TRACKING FILE
# =====================================

df = pd.read_csv("tracking.csv")

# =====================================
# SORT
# =====================================

df = df.sort_values(
    ["track_id", "frame"]
)

# =====================================
# OUTPUTS
# =====================================

tracklets = []

isolated_tracks = []

tracklet_id = 1

# =====================================
# PROCESS EACH TRACK
# =====================================

for track_id in sorted(
    df["track_id"].unique()
):

    track_df = df[
        df["track_id"] == track_id
    ].copy()

    frames = sorted(
        track_df["frame"].tolist()
    )

    if len(frames) == 0:
        continue

    # -----------------------------
    # FIND CONTIGUOUS SEGMENTS
    # -----------------------------

    start_frame = frames[0]

    prev_frame = frames[0]

    segments = []

    for curr_frame in frames[1:]:

        gap = curr_frame - prev_frame

        if gap > 1:

            segments.append(
                (
                    start_frame,
                    prev_frame
                )
            )

            start_frame = curr_frame

        prev_frame = curr_frame

    segments.append(
        (
            start_frame,
            prev_frame
        )
    )

    # -----------------------------
    # SAVE TRACKLETS
    # -----------------------------

    total_track_length = 0

    for seg_start, seg_end in segments:

        length = (
            seg_end -
            seg_start +
            1
        )

        total_track_length += length

        tracklets.append({

            "tracklet_id":
            tracklet_id,

            "parent_track":
            int(track_id),

            "start_frame":
            int(seg_start),

            "end_frame":
            int(seg_end),

            "length":
            int(length)
        })

        tracklet_id += 1

    # -----------------------------
    # ISOLATED TRACK CHECK
    # -----------------------------

    if total_track_length < 5:

        isolated_tracks.append({

            "track_id":
            int(track_id),

            "length":
            int(total_track_length),

            "isolated":
            True
        })

# =====================================
# SAVE FILES
# =====================================

tracklets_df = pd.DataFrame(
    tracklets
)

tracklets_df.to_csv(
    "tracklets.csv",
    index=False
)

isolated_df = pd.DataFrame(
    isolated_tracks
)

isolated_df.to_csv(
    "isolated_tracks.csv",
    index=False
)

# =====================================
# REPORT
# =====================================

print(
    "\n[DONE] tracklets.csv saved"
)

print(
    "[DONE] isolated_tracks.csv saved\n"
)

print(
    "Total Tracklets:",
    len(tracklets_df)
)

print(
    "Isolated Tracks:",
    len(isolated_df)
)

print(
    "\nFirst Tracklets:\n"
)

print(
    tracklets_df.head(20)
)
