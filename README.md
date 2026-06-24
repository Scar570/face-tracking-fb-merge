# Multi-Face Tracking with Forward-Backward Merging

**IIT Guwahati — M.Tech Project**
**Author:** Uttam Biswas

A multi-face tracking pipeline combining RetinaFace detection, ShuffleFaceNet re-identification, and FaceQSORT tracking with a forward-backward trajectory merging stage to reduce identity switches.

---

## Pipeline Overview

```
Video Input
    │
    ▼
RetinaFace (Face Detection)
    │  bounding boxes + 5-point landmarks + confidence
    ▼
ShuffleFaceNet (Face Embedding)
    │  128-d / 512-d identity embeddings (CosFace loss)
    ▼
FaceQSORT Tracker
    │  Kalman filter motion model + Hungarian assignment
    │  Cost = α · d_feat + (1−α) · d_spatial
    ▼
Forward Pass Tracking  ──►  Reverse Video  ──►  Backward Pass Tracking
    │                                                      │
    └──────────────────────────────────────────────────────┘
                          │
                          ▼
              Forward-Backward ID Matching
              (IoA-based Hungarian assignment)
                          │
                          ▼
              Tracklet Merge Candidates
              (temporal + spatial continuity)
                          │
                          ▼
              Appearance Similarity
              (ShuffleFaceNet / ArcFace embeddings)
                          │
                          ▼
              Union-Find Merge
              (final_score = 0.8·merge_score + 0.2·appearance)
                          │
                          ▼
              Merged Tracking Output (MOT format)
```

---

## Repository Structure

```
FaceTracking/
├── RetinaFace/                         # RetinaFace detector (MobileNet-0.25 backbone)
│   └── retinaface/
│       ├── models/retinaface.py        # Model definition
│       ├── data/config.py              # cfg_mnet config
│       └── weights/mobilenet0.25_Final.pth  # Pretrained weights
├── faceqsort.py                        # FaceQSORT tracker core (Kalman + Hungarian)
├── track_faces_faceqsort_shufflenet.py # Main tracking script (video input)
├── run_mot_myfaceqsort.py              # Run tracker on MOT-format sequences
├── reverse_video.py                    # Reverse video for backward pass
├── match_fwd_bwd_ids.py                # Forward-backward ID matching
├── remap_backward_csv.py               # Remap backward track IDs to forward time
└── device_utils.py                     # GPU/CPU utility

ShuffleFaceNet_clean/
├── core/                               # ShuffleFaceNet model architecture
├── model/                              # Pretrained model weights
├── config.py                           # Model config
└── train.py                            # Training script

MTP_eval/
├── mot_merge_pipeline.py               # Trajectory-graph tracklet merging (ArcFace)
├── run_mot_myfaceqsort.py              # Batch evaluation on MOT sequences
├── eval_chokepoint.py                  # Evaluate on ChokePoint dataset
├── chokepoint_to_mot.py                # Convert ChokePoint to MOT format
└── TrackEval/                          # TrackEval evaluation framework

trajectory_graph_demo/
└── graph_pipeline_visual_ids/
    ├── track_faces_faceqsort_shufflenet.py  # Forward tracking
    ├── reverse_video.py                      # Reverse video
    ├── remap_backward_csv.py                 # Remap backward CSV
    ├── match_fwd_bwd_ids.py                  # F/B ID matching
    ├── tracklet_analysis.py                  # Find tracklets from tracking CSV
    ├── candidate_tracklet_merges.py          # Geometry-based merge candidates
    ├── tracklet_representatives.py           # Sample representative frames
    ├── tracklet_embedding_similarity.py      # ShuffleFaceNet appearance similarity
    ├── merge_with_appearance.py              # Compute final_score = 0.8·geo + 0.2·app
    ├── evaluate_thresholds.py                # Sweep merge thresholds
    └── build_graph_json.py                   # Build trajectory graph JSON
```

---

## Dependencies

### System Requirements
- Python 3.10
- CUDA 12.x (optional but recommended)
- Ubuntu 22.04

### Python Packages

```bash
pip install torch torchvision          # PyTorch (CUDA build recommended)
pip install opencv-python-headless
pip install numpy pandas scipy
pip install insightface                # For ArcFace in mot_merge_pipeline.py
pip install onnxruntime-gpu            # GPU inference for insightface
# Install onnxruntime-gpu wheel manually if SSL issues:
# Download from https://pypi.org/project/onnxruntime-gpu/1.18.0/#files
# pip install onnxruntime_gpu-1.18.0-cp310-cp310-manylinux_2_28_x86_64.whl
pip install Pillow torchvision
```

### Model Weights

| Model | Location on Server | Download |
|---|---|---|
| RetinaFace (MobileNet-0.25) | `FaceTracking/RetinaFace/retinaface/weights/mobilenet0.25_Final.pth` | [RetinaFace repo](https://github.com/biubug6/Pytorch_Retinaface) |
| ShuffleFaceNet | `ShuffleFaceNet_clean/model/` | Trained on CASIA-WebFace |
| ArcFace (buffalo_l) | `~/.insightface/models/buffalo_l/` | Auto-downloaded by insightface |

---

## How to Run

### Step 1 — Forward Tracking (FaceQSORT)

Run FaceQSORT tracker on a video file:

```bash
python3 FaceTracking/track_faces_faceqsort_shufflenet.py \
    --video /path/to/video.mp4 \
    --output-dir /path/to/output/ \
    --conf-threshold 0.5 \
    --max-age 30 \
    --min-hits 3
```

**Output:** `output/tracking.csv` with columns `frame, track_id, l, t, r, b`

---

### Step 2 — Forward-Backward Merging

This is the core contribution — reduces identity switches by running a backward pass and merging tracklets.

#### 2a. Reverse the video
```bash
python3 FaceTracking/reverse_video.py \
    --input /path/to/video.mp4 \
    --output /path/to/video_reversed.mp4
```

#### 2b. Run backward tracking
```bash
python3 FaceTracking/track_faces_faceqsort_shufflenet.py \
    --video /path/to/video_reversed.mp4 \
    --output-dir /path/to/output_bwd/
```

#### 2c. Remap backward track IDs to forward timeline
```bash
cd /path/to/output_dir/
python3 FaceTracking/remap_backward_csv.py
# Input:  output_bwd/tracking.csv
# Output: tracks_bwd_rev.csv
```

#### 2d. Match forward and backward IDs (IoA-based Hungarian)
```bash
python3 FaceTracking/match_fwd_bwd_ids.py
# Input:  tracking.csv + tracks_bwd_rev.csv
# Output: fwd_bwd_matches.csv, ambiguity_events.csv
```

#### 2e. Find tracklet merge candidates (geometry)
```bash
python3 trajectory_graph_demo/graph_pipeline_visual_ids/tracklet_analysis.py
python3 trajectory_graph_demo/graph_pipeline_visual_ids/candidate_tracklet_merges.py
# Output: tracklets.csv, candidate_tracklet_merges.csv
```

#### 2f. Compute appearance similarity (ShuffleFaceNet)
```bash
python3 trajectory_graph_demo/graph_pipeline_visual_ids/tracklet_representatives.py
python3 trajectory_graph_demo/graph_pipeline_visual_ids/tracklet_embedding_similarity.py
# Output: tracklet_representatives.csv, appearance_similarity.csv
```

#### 2g. Compute final merge scores and apply merging
```bash
python3 trajectory_graph_demo/graph_pipeline_visual_ids/merge_with_appearance.py
# Output: candidate_tracklet_merges_v2.csv (with final_score = 0.8·geo + 0.2·appearance)
```

Apply Union-Find merge at threshold 0.80 and render merged video:

```python
import pandas as pd, numpy as np, cv2
from collections import defaultdict

THRESHOLD = 0.80
tracklets = pd.read_csv('tracklets.csv')
tracking  = pd.read_csv('tracking.csv')
merges    = pd.read_csv('candidate_tracklet_merges_v2.csv')

parent = {int(t['tracklet_id']): int(t['tracklet_id']) for _, t in tracklets.iterrows()}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(x, y):
    rx, ry = find(x), find(y)
    if rx == ry: return
    if rx < ry: parent[ry] = rx
    else: parent[rx] = ry

for _, row in merges.iterrows():
    if row['final_score'] >= THRESHOLD:
        union(int(row['tracklet_A']), int(row['tracklet_B']))

root_to_id = {}
for _, t in tracklets.iterrows():
    root = find(int(t['tracklet_id']))
    pt = int(t['parent_track'])
    if root not in root_to_id or pt < root_to_id[root]:
        root_to_id[root] = pt

intervals = defaultdict(list)
for _, t in tracklets.iterrows():
    pt = int(t['parent_track'])
    sf, ef = int(t['start_frame']), int(t['end_frame'])
    new_id = root_to_id[find(int(t['tracklet_id']))]
    intervals[pt].append((sf, ef, new_id))

new_rows = []
for _, row in tracking.iterrows():
    pt, frame = int(row['track_id']), int(row['frame'])
    new_id = pt
    for sf, ef, nid in intervals.get(pt, []):
        if sf <= frame <= ef: new_id = nid; break
    new_rows.append({'frame': frame, 'track_id': new_id,
                     'l': row['l'], 't': row['t'], 'r': row['r'], 'b': row['b']})

result = pd.DataFrame(new_rows)
print(f'Before: {tracking["track_id"].nunique()} IDs → After: {result["track_id"].nunique()} IDs')
```

---

### Step 3 — Trajectory-Graph Merging (Alternative / Post-processing)

For large-scale videos, use the ArcFace-based trajectory-graph merging pipeline:

```bash
# Convert FaceQSORT CSV output to MOT format first
python3 -c "
import pandas as pd
df = pd.read_csv('tracking.csv')
df['w'] = df['r'] - df['l']; df['h'] = df['b'] - df['t']
df['conf'] = 1; df['x'] = -1; df['y'] = -1; df['z'] = -1
df[['frame','track_id','l','t','w','h','conf','x','y','z']].to_csv('tracking_mot.txt', index=False, header=False)
"

# Run merge pipeline
python3 MTP_eval/mot_merge_pipeline.py \
    --mot-file    tracking_mot.txt \
    --img-dir     /path/to/img1/ \
    --output-file tracking_merged.txt \
    --threshold   0.40 \
    --min-tracklet-len 15
```

**Note:** Requires insightface buffalo_l (auto-downloaded). GPU strongly recommended — install `onnxruntime-gpu` for CUDA inference.

---

### Step 4 — Evaluation (ChokePoint / MOT format)

```bash
# Convert ChokePoint dataset to MOT format
python3 MTP_eval/chokepoint_to_mot.py \
    --chokepoint-dir /path/to/ChokePoint/ \
    --output-dir     /path/to/chokepoint_mot/

# Run tracker on all sequences
python3 MTP_eval/run_mot_myfaceqsort.py \
    --mot-dir     /path/to/chokepoint_mot/ \
    --sequence    P1E_S1_C1 \
    --output-dir  /path/to/mot_results/ \
    --tracker-name MyFaceQSORT

# Evaluate with TrackEval
python3 MTP_eval/eval_chokepoint.py \
    --results-dir /path/to/mot_results/ \
    --gt-dir      /path/to/chokepoint_mot/
```

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `--conf-threshold` | 0.5 | RetinaFace detection confidence threshold |
| `--max-age` | 30 | Frames before a track is deleted |
| `--min-hits` | 3 | Detections before track is confirmed |
| `--alpha` | 0.6 | Weight of appearance vs spatial cost |
| `--threshold` (merge) | 0.40 | Final score threshold for tracklet merging |
| `--min-tracklet-len` | 15 | Minimum tracklet length for merging |
| `THRESHOLD` (FB merge) | 0.80 | Union-Find threshold for F/B merging |

---

## Important Notes

1. **Hardcoded paths:** `track_faces_faceqsort_shufflenet.py` has absolute paths to `RETINAFACE_ROOT` and `SHUFFLE_ROOT`. Update these before running on a new machine.
2. **`os.chdir()`:** The script changes working directory to RetinaFace root at import time — always pass absolute paths to `--output-dir`.
3. **GPU for onnxruntime:** The standard `onnxruntime` package is CPU-only. For GPU inference with insightface, install `onnxruntime-gpu` matching your CUDA version.
4. **CUDA 12.x:** `onnxruntime-gpu==1.18.0` (cp310, manylinux) is compatible with CUDA 12.5.

---

## Results

### ChokePoint Dataset

| Method | HOTA↑ | MOTA↑ | IDF1↑ | IDSW↓ |
|---|---|---|---|---|
| HybridSORT | 88.93 | 88.43 | 88.79 | 65 |
| OC-SORT | 88.77 | 88.51 | 88.76 | 64 |
| BoT-FaceSORT | 82.91 | 85.20 | 87.35 | 66 |
| Deep OC-SORT | 82.98 | 80.95 | 82.77 | 107 |
| StrongSORT | 81.63 | 82.91 | 79.92 | 728 |
| BoT-SORT | 79.52 | 80.87 | 85.05 | 69 |
| ByteTrack | 79.45 | 82.07 | 85.49 | 69 |
| DeepSORT | 72.33 | 65.67 | 73.39 | 1612 |
| **Proposed (FaceQSORT + FB Merging)** | **83.52** | **91.16** | **95.65** | **0** |

**Proposed achieves #1 MOTA, #1 IDF1, and 0 identity switches on ChokePoint.**

### MovieShots Dataset (MovieShot-8)

| Method | Protocol | HOTA↑ | MOTA↑ | IDF1↑ | IDSW↓ |
|---|---|---|---|---|---|
| BoT-FaceSORT | MovieShot-10 | 47.39 | 84.03 | 39.33 | 902 |
| HybridSORT | MovieShot-10 | 45.88 | 82.92 | 34.97 | 803 |
| OC-SORT | MovieShot-10 | 42.43 | 80.37 | 31.62 | 923 |
| StrongSORT | MovieShot-10 | 42.28 | 81.25 | 30.75 | 2711 |
| BoT-SORT | MovieShot-10 | 40.90 | 82.76 | 30.61 | 1007 |
| ByteTrack | MovieShot-10 | 40.68 | 82.53 | 31.03 | 1009 |
| Deep OC-SORT | MovieShot-10 | 40.19 | 74.27 | 28.49 | 1164 |
| DeepSORT | MovieShot-10 | 36.84 | 60.63 | 25.36 | 3025 |
| **Proposed (FaceQSORT + FB Merging)** | **MovieShot-8** | **39.17** | **74.54** | **41.33** | **833** |

**Improvement over FaceQSORT baseline: +7.67 HOTA, +1.91 MOTA, +16.72 IDF1, −1139 IDSW (−58%)**

*Note: Proposed method evaluated on MovieShot-8 (8 sequences); other methods use MovieShot-10. Not a strict fair comparison.*

---

## Citation

```
@mastersthesis{biswas2026multiface,
  author = {Uttam Biswas},
  title  = {Multi-Face Tracking with Forward-Backward Trajectory Merging},
  school = {Indian Institute of Technology Guwahati},
  year   = {2026}
}
```
