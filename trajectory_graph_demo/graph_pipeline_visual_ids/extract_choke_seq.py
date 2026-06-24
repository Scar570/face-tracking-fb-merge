import cv2, json, os
import numpy as np

# Load tracking data
tracks = {}
with open('/home/pguha6/trajectory_graph_demo/datasets/FaceQSORT_Mamba/FaceQSORT_Mamba_final/FaceQSORT_baseline/test_output/tracks.jsonl') as f:
    for line in f:
        d = json.loads(line)
        tid = d['track_id']
        if tid not in tracks:
            tracks[tid] = []
        tracks[tid].append(d)

# Sort each track by frame
for tid in tracks:
    tracks[tid].sort(key=lambda x: x['frame'])

# Find 3 longest tracks
lengths = {tid: len(dets) for tid, dets in tracks.items()}
top3 = sorted(lengths, key=lengths.get, reverse=True)[:3]
print(f"Top 3 tracks: {top3}, lengths: {[lengths[t] for t in top3]}")

video_path = '/home/pguha6/trajectory_graph_demo/datasets/FaceQSORT_Mamba/FaceQSORT_Mamba_final/FaceQSORT_baseline/test_output/tracked.mp4'
cap = cv2.VideoCapture(video_path)
print(f"Total frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")

os.makedirs('choke_seq_frames', exist_ok=True)
colors = [(0,0,255), (0,255,0), (255,100,0)]

for row_idx, tid in enumerate(top3):
    dets = tracks[tid]
    indices = np.linspace(0, len(dets)-1, 4, dtype=int)
    chosen = [dets[i] for i in indices]
    color = colors[row_idx]
    print(f"Track {tid}: frames {[d['frame'] for d in chosen]}")

    for col_idx, det in enumerate(chosen):
        fnum = det['frame']
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum - 1)
        ret, frame = cap.read()
        if not ret:
            print(f"  Could not read frame {fnum}")
            continue

        x1,y1,x2,y2 = int(det['x1']),int(det['y1']),int(det['x2']),int(det['y2'])
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        label = f'ID {tid}'
        cv2.rectangle(frame, (x1, y1-22), (x1+60, y1), color, -1)
        cv2.putText(frame, label, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

        fname = f'choke_seq_frames/row{row_idx+1}_col{col_idx+1}_track{tid}_f{fnum}.png'
        cv2.imwrite(fname, frame)
        print(f"  Saved {fname}")

cap.release()
print("Done")
