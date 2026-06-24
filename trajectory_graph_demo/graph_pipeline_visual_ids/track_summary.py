import pandas as pd

df = pd.read_csv("tracking.csv")

summary = []

for tid, group in df.groupby("track_id"):

    start_frame = int(group["frame"].min())
    end_frame   = int(group["frame"].max())

    length = end_frame - start_frame + 1

    summary.append([
        tid,
        start_frame,
        end_frame,
        length
    ])

summary_df = pd.DataFrame(
    summary,
    columns=[
        "track_id",
        "start_frame",
        "end_frame",
        "length"
    ]
)

summary_df = summary_df.sort_values("start_frame")

summary_df.to_csv(
    "track_summary.csv",
    index=False
)

print(summary_df)
