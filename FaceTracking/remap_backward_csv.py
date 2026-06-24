import csv
import cv2

video_path = "/home/pguha6/FaceTracking/Crowd.mp4"
csv_in = "/home/pguha6/FaceTracking/tracks_bwd_rev.csv"
csv_out = "/home/pguha6/FaceTracking/tracks_bwd.csv"

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError("Could not open original video")
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

rows = []
with open(csv_in, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        f_rev = int(row["frame"])
        f_orig = N - 1 - f_rev
        rows.append({
            "frame": f_orig,
            "track_id": int(row["track_id"]),
            "l": int(row["l"]),
            "t": int(row["t"]),
            "r": int(row["r"]),
            "b": int(row["b"]),
        })

rows.sort(key=lambda x: (x["frame"], x["track_id"]))

with open(csv_out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "track_id", "l", "t", "r", "b"])
    for row in rows:
        writer.writerow([row["frame"], row["track_id"], row["l"], row["t"], row["r"], row["b"]])

print("saved:", csv_out)
print("total_rows:", len(rows))
print("num_frames_original:", N)
