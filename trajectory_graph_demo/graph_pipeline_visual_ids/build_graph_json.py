import os
import cv2
import json
import pandas as pd

VIDEO_PATH = "video.mp4"

CSV_PATH = "tracking.csv"

OUTPUT_JSON = "graph.json"

FACE_DIR = "face_crops"

os.makedirs(FACE_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

nodes = []

links = []

node_id = 0

track_groups = {}

frame_cache = {}

# =======================================
# ASSIGN A VISUAL LANE TO EACH TRACK
# =======================================

unique_tracks = sorted(df["track_id"].unique())

lane_map = {}

for idx, tid in enumerate(unique_tracks):

    lane_map[tid] = 100 + idx * 180

# =======================================
# PROCESS EACH DETECTION
# =======================================

for idx, row in df.iterrows():

    frame_num = int(row["frame"])

    track_id = int(row["track_id"])

    l = int(row["l"])
    t = int(row["t"])
    r = int(row["r"])
    b = int(row["b"])

    # -----------------------------------
    # LOAD FRAME
    # -----------------------------------

    if frame_num not in frame_cache:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

        ret, frame = cap.read()

        if not ret:
            continue

        frame_cache[frame_num] = frame

    frame = frame_cache[frame_num]

    # -----------------------------------
    # FACE CROP
    # -----------------------------------

    crop = frame[t:b, l:r]

    if crop.size == 0:
        continue

    crop = cv2.resize(crop, (40, 40))

    crop_name = f"face_{node_id}.jpg"

    crop_path = os.path.join(FACE_DIR, crop_name)

    cv2.imwrite(crop_path, crop)

    # -----------------------------------
    # NODE
    # -----------------------------------

    node = {

        "id": node_id,

        "track_id": track_id,

        "frame": frame_num,

        "x": frame_num * 25,

        # Each track gets its own lane
        "y": lane_map[track_id],

        "image": crop_path
    }

    nodes.append(node)

    if track_id not in track_groups:
        track_groups[track_id] = []

    track_groups[track_id].append(node)

    node_id += 1

# =======================================
# BUILD LINKS
# =======================================

for track_id, items in track_groups.items():

    items = sorted(items, key=lambda x: x["frame"])

    for i in range(len(items) - 1):

        a = items[i]
        b = items[i + 1]

        links.append({

            "source": a["id"],

            "target": b["id"],

            "track_id": track_id
        })

# =======================================
# SAVE JSON
# =======================================

graph = {

    "nodes": nodes,

    "links": links
}

with open(OUTPUT_JSON, "w") as f:

    json.dump(graph, f)

print("[DONE] graph.json created")

print("\nTrack Lane Mapping:")

for tid in unique_tracks:
    print(f"Track {tid} -> Lane {lane_map[tid]}")
