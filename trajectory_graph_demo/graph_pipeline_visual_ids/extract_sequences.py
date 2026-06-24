import cv2
import pandas as pd
import numpy as np
import os

tracking = pd.read_csv('tracking.csv')

# Find 3 longest tracks by frame count
track_lengths = tracking.groupby('track_id')['frame'].count().sort_values(ascending=False)
top_tracks = track_lengths.head(3).index.tolist()
print(f"Top 3 tracks: {top_tracks}")

cap = cv2.VideoCapture('tracked_output.mp4')
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video has {total_frames} frames")

os.makedirs('seq_frames', exist_ok=True)

colors = [(0,0,255), (0,255,0), (255,100,0)]  # red, green, blue per row

for row_idx, track_id in enumerate(top_tracks):
    person_frames = tracking[tracking['track_id'] == track_id].sort_values('frame')
    frame_nums = person_frames['frame'].values
    
    # Pick 4 evenly spaced frames
    indices = np.linspace(0, len(frame_nums)-1, 4, dtype=int)
    chosen_frames = frame_nums[indices]
    print(f"Track {track_id}: frames {chosen_frames}")
    
    color = colors[row_idx]
    
    for col_idx, fnum in enumerate(chosen_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnum - 1)
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Get bounding box for this track at this frame
        row_data = person_frames[person_frames['frame'] == fnum]
        if row_data.empty:
            # find nearest frame
            nearest = person_frames.iloc[(person_frames['frame'] - fnum).abs().argsort()[:1]]
            row_data = nearest
        
        l = int(row_data['l'].values[0])
        t = int(row_data['t'].values[0])
        r = int(row_data['r'].values[0])
        b = int(row_data['b'].values[0])
        
        # Draw box and ID label
        cv2.rectangle(frame, (l, t), (r, b), color, 2)
        label = f'ID {track_id}'
        cv2.rectangle(frame, (l, t-22), (l+60, t), color, -1)
        cv2.putText(frame, label, (l+2, t-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        
        fname = f'seq_frames/row{row_idx+1}_col{col_idx+1}_track{track_id}_f{fnum}.png'
        cv2.imwrite(fname, frame)
        print(f"  Saved {fname}")

cap.release()
print("Done")
