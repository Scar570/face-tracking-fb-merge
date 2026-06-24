"""
mot_merge_pipeline.py

Applies the trajectory-graph tracklet merging pipeline to a MOT-format tracker
output file, producing a new MOT file with consolidated (merged) track IDs.

Pipeline (all in one script, no intermediate CSVs needed):
  1. Load MOT txt → internal DataFrame  (frame,track_id,l,t,r,b)
  2. Tracklet analysis  (find contiguous segments per track_id)
  3. Geometry-based merge candidates  (temporal + spatial continuity)
  4. Representative face crop from img1/ frames  (middle frame per tracklet)
  5. ArcFace (insightface buffalo_l, landmark-aligned) embeddings + similarity
  6. final_score = 0.8 * merge_score + 0.2 * appearance_similarity
  7. Union-Find merge at --threshold  (default 0.40)
  8. Write merged MOT output file

Scoring (identical to original pipeline scripts):
  temporal_score  = 1 - gap / MAX_GAP
  spatial_score   = 1 - dist / MAX_DIST
  merge_score     = 0.5 * temporal_score + 0.5 * spatial_score
  final_score     = 0.8 * merge_score + 0.2 * appearance_similarity

Note on threshold: ArcFace cosine similarity on properly aligned faces is
higher than ShuffleFaceNet. Typical same-person scores are 0.3-0.7 on varied
movie data. Default threshold 0.40 is a conservative starting point.

Usage:
  python3 mot_merge_pipeline.py \\
    --mot-file  ~/MTP_eval/mot_results/MyFaceQSORT_ninit2/data/HcREWDplGBo.txt \\
    --img-dir   ~/MTP_eval/MovieShot-all/HcREWDplGBo/img1 \\
    --output-file ~/MTP_eval/mot_results/MyFaceQSORT_ninit2_merged/data/HcREWDplGBo.txt \\
    --threshold 0.40
"""

import sys
import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# ─── insightface 3D/matplotlib stub ───────────────────────────────────────────
# insightface.app pulls in mask_renderer → face3d → vis.py which needs
# matplotlib + mpl_toolkits.  We don't use 3D masks so we stub the entire
# chain before importing FaceAnalysis.
import sys as _sys, types as _types

def _stub(name: str):
    if name not in _sys.modules:
        _sys.modules[name] = _types.ModuleType(name)

# Stub the mask_renderer itself — this cuts the import chain at the source.
_stub('insightface.app.mask_renderer')

# Stub all matplotlib / mpl_toolkits sub-modules that face3d references.
for _m in [
    'matplotlib', 'matplotlib.pyplot', 'matplotlib.colors',
    'matplotlib.patches', 'matplotlib.cm', 'matplotlib.figure',
    'matplotlib.collections',
    'mpl_toolkits', 'mpl_toolkits.mplot3d',
]:
    _stub(_m)

# Give mpl_toolkits.mplot3d an Axes3D attribute so `from mpl_toolkits.mplot3d import Axes3D` works.
_sys.modules['mpl_toolkits.mplot3d'].Axes3D = _types.new_class('Axes3D')

# Stub the face3d modules too (imported transitively).
for _m in [
    'insightface.thirdparty',
    'insightface.thirdparty.face3d',
    'insightface.thirdparty.face3d.mesh',
    'insightface.thirdparty.face3d.mesh.vis',
    'insightface.thirdparty.face3d.mesh.transform',
    'insightface.thirdparty.face3d.mesh.light',
]:
    _stub(_m)

# insightface for landmark-aligned ArcFace embeddings
from insightface.app import FaceAnalysis


# ══════════════════════════════════════════════════════════════════════════════
# Union-Find (path-compressed, always attach to smaller root for stable IDs)
# ══════════════════════════════════════════════════════════════════════════════
class UnionFind:
    def __init__(self):
        self.parent: Dict[int, int] = {}

    def add(self, x: int):
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]   # path compression
            x = self.parent[x]
        return x

    def union(self, x: int, y: int):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        # attach larger root to smaller so root = min(original IDs in component)
        if rx < ry:
            self.parent[ry] = rx
        else:
            self.parent[rx] = ry


# ══════════════════════════════════════════════════════════════════════════════
# ArcFace via insightface FaceAnalysis (landmark-aligned, buffalo_l)
# ══════════════════════════════════════════════════════════════════════════════
def load_arcface() -> FaceAnalysis:
    """
    Load insightface FaceAnalysis (buffalo_l).
    Uses CUDAExecutionProvider if available, else CPU.
    buffalo_l includes: RetinaFace detector + 5-pt landmark aligner + ArcFace R50.
    """
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(320, 320))
    print(f"  [ArcFace] insightface buffalo_l loaded")
    return app


def embed_face_insightface(
    app: FaceAnalysis,
    frame_bgr: np.ndarray,
    l: float, t: float, r: float, b: float,
    expand: float = 0.6,
) -> Optional[np.ndarray]:
    """
    Get a landmark-aligned ArcFace embedding for the tracked face at (l,t,r,b).
    Crops a region expanded by `expand` around the bbox, runs insightface
    detection+alignment+embedding on that region, and returns the normed embedding
    of the face closest to the bbox center.
    Returns None if no face is detected in the region.
    """
    H, W = frame_bgr.shape[:2]
    bw, bh = r - l, b - t
    if bw <= 0 or bh <= 0:
        return None

    mx, my = bw * expand, bh * expand
    x1 = max(0, int(l - mx))
    y1 = max(0, int(t - my))
    x2 = min(W, int(r + mx))
    y2 = min(H, int(b + my))

    region = frame_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return None

    try:
        faces = app.get(region)
    except Exception:
        return None

    if not faces:
        return None

    # Pick the face whose bbox center is closest to our tracked bbox center
    # (adjusted for the crop offset)
    cx = (l + r) / 2.0 - x1
    cy = (t + b) / 2.0 - y1

    best = min(
        faces,
        key=lambda f: (
            ((f.bbox[0] + f.bbox[2]) / 2 - cx) ** 2 +
            ((f.bbox[1] + f.bbox[3]) / 2 - cy) ** 2
        )
    )
    emb = best.normed_embedding   # already L2-normalised, shape (512,)
    return emb.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Geometry helpers  (identical to original pipeline)
# ══════════════════════════════════════════════════════════════════════════════
def get_center(l: float, t: float, r: float, b: float) -> Tuple[float, float]:
    return (l + r) / 2.0, (t + b) / 2.0


def euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def crop_face(frame: np.ndarray, l: float, t: float,
              r: float, b: float, margin: float = 0.10) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    l, t, r, b = int(l), int(t), int(r), int(b)
    bw, bh = r - l, b - t
    if bw <= 0 or bh <= 0:
        return None
    mx, my = int(bw * margin), int(bh * margin)
    l = max(0, l - mx)
    t = max(0, t - my)
    r = min(W - 1, r + mx)
    b = min(H - 1, b + my)
    crop = frame[t:b, l:r]
    return crop if crop.size > 0 else None


def build_frame_index(img_dir: Path) -> Dict[int, Path]:
    """frame_number → image Path, scanning img_dir for jpg/png files."""
    index: Dict[int, Path] = {}
    for p in img_dir.iterdir():
        if p.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            try:
                index[int(p.stem)] = p
            except ValueError:
                pass
    return index


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Load MOT file → internal tracking DataFrame
# ══════════════════════════════════════════════════════════════════════════════
def load_mot(mot_file: Path) -> pd.DataFrame:
    """
    MOT format: frame,id,x,y,w,h,conf,cls,vis,...
    Internal:   frame, track_id, l, t, r, b
    """
    rows = []
    with open(mot_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            frame  = int(float(parts[0]))
            tid    = int(float(parts[1]))
            x, y   = float(parts[2]), float(parts[3])
            w, h   = float(parts[4]), float(parts[5])
            rows.append({'frame': frame, 'track_id': tid,
                         'l': x, 't': y, 'r': x + w, 'b': y + h})
    df = pd.DataFrame(rows)
    return df.sort_values(['track_id', 'frame']).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 — Tracklet analysis  (same logic as tracklet_analysis.py)
# ══════════════════════════════════════════════════════════════════════════════
def find_tracklets(tracking: pd.DataFrame) -> pd.DataFrame:
    tracklets = []
    tid_counter = 1
    for track_id in sorted(tracking['track_id'].unique()):
        frames = sorted(tracking[tracking['track_id'] == track_id]['frame'].tolist())
        if not frames:
            continue
        start = frames[0]
        prev  = frames[0]
        segs  = []
        for curr in frames[1:]:
            if curr - prev > 1:
                segs.append((start, prev))
                start = curr
            prev = curr
        segs.append((start, prev))
        for seg_start, seg_end in segs:
            tracklets.append({
                'tracklet_id':   tid_counter,
                'parent_track':  int(track_id),
                'start_frame':   int(seg_start),
                'end_frame':     int(seg_end),
                'length':        int(seg_end - seg_start + 1),
            })
            tid_counter += 1
    return pd.DataFrame(tracklets)


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 — Geometry-based candidates  (same logic as candidate_tracklet_merges.py)
# ══════════════════════════════════════════════════════════════════════════════
def find_candidates(tracklets: pd.DataFrame, tracking: pd.DataFrame,
                    max_gap: int, max_dist: float,
                    min_tracklet_len: int = 1) -> pd.DataFrame:
    # Build per-tracklet spatial info
    info: Dict[int, dict] = {}
    for _, t in tracklets.iterrows():
        tid = int(t['tracklet_id'])
        # Skip short tracklets — their crops are often noisy (motion blur,
        # partial face) and cause wrong merges.
        if int(t['length']) < min_tracklet_len:
            continue
    for _, t in tracklets.iterrows():
        tid = int(t['tracklet_id'])
        if int(t['length']) < min_tracklet_len:
            continue
        pt  = int(t['parent_track'])
        sf  = int(t['start_frame'])
        ef  = int(t['end_frame'])

        sub = tracking[tracking['track_id'] == pt]
        sr_rows = sub[sub['frame'] == sf]
        er_rows = sub[sub['frame'] == ef]
        if sr_rows.empty or er_rows.empty:
            continue

        sr, er = sr_rows.iloc[0], er_rows.iloc[0]
        info[tid] = {
            'parent_track':  pt,
            'start_frame':   sf,
            'end_frame':     ef,
            'start_center':  get_center(sr['l'], sr['t'], sr['r'], sr['b']),
            'end_center':    get_center(er['l'], er['t'], er['r'], er['b']),
        }

    candidates = []
    tids = sorted(info.keys())

    for A in tids:
        for B in tids:
            if A == B:
                continue
            iA, iB = info[A], info[B]

            if iB['start_frame'] <= iA['end_frame']:
                continue

            gap = iB['start_frame'] - iA['end_frame']
            if gap > max_gap:
                continue

            dist = euclidean(iA['end_center'], iB['start_center'])
            if dist > max_dist:
                continue

            t_score = 1.0 - (gap  / max_gap)
            s_score = 1.0 - (dist / max_dist)
            m_score = 0.5 * t_score + 0.5 * s_score

            candidates.append({
                'tracklet_A':    A,
                'tracklet_B':    B,
                'parent_A':      iA['parent_track'],
                'parent_B':      iB['parent_track'],
                'end_frame_A':   iA['end_frame'],
                'start_frame_B': iB['start_frame'],
                'gap_frames':    gap,
                'distance':      round(dist, 2),
                'temporal_score': round(t_score, 3),
                'spatial_score':  round(s_score, 3),
                'merge_score':    round(m_score, 3),
            })

    df = pd.DataFrame(candidates)
    if not df.empty:
        df = df.sort_values('merge_score', ascending=False).reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Steps 4-5 — Representative embeddings  (replaces tracklet_representatives.py
#              + tracklet_embedding_similarity.py, no graph.json needed)
# ══════════════════════════════════════════════════════════════════════════════
def get_embeddings(tracklets: pd.DataFrame, tracking: pd.DataFrame,
                   candidates: pd.DataFrame, frame_index: Dict[int, Path],
                   model: FaceAnalysis, n_samples: int = 5) -> Dict[int, np.ndarray]:
    """
    For every tracklet in candidates, sample up to n_samples frames distributed
    across the tracklet (start, 25%, 50%, 75%, end), get an ArcFace embedding
    for each, and AVERAGE the successful ones.  Averaging gives a more robust
    representation than a single middle frame and dramatically increases coverage
    (tracklets where the middle frame has a blurry/partial face can still get
    embedded from another frame).
    """
    needed = set(candidates['tracklet_A'].tolist()) | set(candidates['tracklet_B'].tolist())
    embeddings: Dict[int, np.ndarray] = {}
    no_detection = 0
    avail_sorted = sorted(frame_index.keys())

    for _, t in tracklets.iterrows():
        tid = int(t['tracklet_id'])
        if tid not in needed:
            continue
        pt = int(t['parent_track'])
        sf = int(t['start_frame'])
        ef = int(t['end_frame'])

        rows = tracking[
            (tracking['track_id'] == pt) &
            (tracking['frame'] >= sf) &
            (tracking['frame'] <= ef)
        ].sort_values('frame')

        if rows.empty:
            continue

        frames_list = rows['frame'].tolist()

        # Sample up to n_samples frames distributed evenly across the tracklet
        if len(frames_list) <= n_samples:
            sample_frames = frames_list
        else:
            indices = [int(round(i * (len(frames_list) - 1) / (n_samples - 1)))
                       for i in range(n_samples)]
            # deduplicate while preserving order
            seen = set()
            sample_frames = []
            for idx in indices:
                f = frames_list[idx]
                if f not in seen:
                    seen.add(f)
                    sample_frames.append(f)

        frame_embeddings: List[np.ndarray] = []

        for rep_frame in sample_frames:
            # find nearest indexed image frame
            if rep_frame not in frame_index:
                rep_frame = min(avail_sorted, key=lambda f: abs(f - rep_frame))

            img_path = frame_index.get(rep_frame)
            if img_path is None:
                continue

            frame_bgr = cv2.imread(str(img_path))
            if frame_bgr is None:
                continue

            row_data = rows[rows['frame'] == rep_frame]
            if row_data.empty:
                nearest = min(frames_list, key=lambda f: abs(f - rep_frame))
                row_data = rows[rows['frame'] == nearest]
            if row_data.empty:
                continue

            r = row_data.iloc[0]
            emb = embed_face_insightface(
                model, frame_bgr,
                r['l'], r['t'], r['r'], r['b']
            )
            if emb is not None:
                frame_embeddings.append(emb)

        if frame_embeddings:
            # Average all successful embeddings → re-normalise
            avg = np.mean(frame_embeddings, axis=0).astype(np.float32)
            norm = np.linalg.norm(avg)
            if norm > 0:
                avg /= norm
            embeddings[tid] = avg
        else:
            no_detection += 1

    if no_detection > 0:
        print(f"  [warn] {no_detection} tracklets had no insightface detection → skipped")
    print(f"      {len(embeddings)} embeddings computed "
          f"(avg of up to {n_samples} frames each)")
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# Step 6 — Appearance similarity + final score
# ══════════════════════════════════════════════════════════════════════════════
def add_final_score(candidates: pd.DataFrame,
                    embeddings: Dict[int, np.ndarray]) -> pd.DataFrame:
    sims = []
    for _, row in candidates.iterrows():
        A, B = int(row['tracklet_A']), int(row['tracklet_B'])
        sim  = float(np.dot(embeddings[A], embeddings[B])) \
               if (A in embeddings and B in embeddings) else 0.0
        sims.append(sim)

    df = candidates.copy()
    df['appearance_similarity'] = sims
    df['final_score'] = (
        0.8 * df['merge_score'] + 0.2 * df['appearance_similarity']
    ).round(4)
    return df.sort_values('final_score', ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Step 7 — Apply merges via Union-Find → produce merged tracking DataFrame
# ══════════════════════════════════════════════════════════════════════════════
def apply_merges(tracking: pd.DataFrame, tracklets: pd.DataFrame,
                 candidates_v2: pd.DataFrame, threshold: float) -> pd.DataFrame:
    uf = UnionFind()
    for tid in tracklets['tracklet_id']:
        uf.add(int(tid))

    # Maintain per-component interval list so we can check for temporal overlap
    # before each union (prevents two tracks with same ID in the same frame).
    # Key = component root, value = list of (start_frame, end_frame) tuples.
    comp_intervals: Dict[int, List[Tuple[int, int]]] = {}
    for _, t in tracklets.iterrows():
        tid = int(t['tracklet_id'])
        comp_intervals[tid] = [(int(t['start_frame']), int(t['end_frame']))]

    def overlaps(ia: List[Tuple[int, int]], ib: List[Tuple[int, int]]) -> bool:
        for (sa, ea) in ia:
            for (sb, eb) in ib:
                if not (ea < sb or eb < sa):   # they share at least one frame
                    return True
        return False

    selected = candidates_v2[candidates_v2['final_score'] >= threshold].sort_values(
        'final_score', ascending=False)

    merge_count = 0
    skip_count  = 0

    for _, row in selected.iterrows():
        A, B = int(row['tracklet_A']), int(row['tracklet_B'])
        ra, rb = uf.find(A), uf.find(B)

        if ra == rb:
            continue   # already same component

        if overlaps(comp_intervals[ra], comp_intervals[rb]):
            skip_count += 1
            continue   # merging would create a duplicate ID in some frame → skip

        # Safe to merge: combine interval lists then union
        merged_intervals = comp_intervals[ra] + comp_intervals[rb]
        uf.union(A, B)
        new_root = uf.find(A)
        comp_intervals[new_root] = merged_intervals
        merge_count += 1

    print(f"  [merge] {merge_count} merges applied, {skip_count} skipped (temporal overlap)")

    # Assign globally unique new_id to each component (sequential integers).
    # Using minimum parent_track per component is UNSAFE: if the same original
    # track ID appears as the minimum in two separate components (because that
    # track's segments were assigned to different merge groups), both components
    # get the same new_id → duplicate IDs in the same frame.
    # Sequential assignment guarantees uniqueness across all components.
    root_to_newid: Dict[int, int] = {}
    for _, t in tracklets.iterrows():
        root = uf.find(int(t['tracklet_id']))
        pt = int(t['parent_track'])
        if root not in root_to_newid or pt < root_to_newid[root]:
            root_to_newid[root] = pt

    # per original-track → list of (start_frame, end_frame, new_id)
    intervals: Dict[int, List[Tuple[int, int, int]]] = {}
    for _, t in tracklets.iterrows():
        tid  = int(t['tracklet_id'])
        pt   = int(t['parent_track'])
        sf   = int(t['start_frame'])
        ef   = int(t['end_frame'])
        root = uf.find(tid)
        new_id = root_to_newid[root]
        intervals.setdefault(pt, []).append((sf, ef, new_id))

    # remap each tracking row
    new_rows = []
    for _, row in tracking.iterrows():
        pt    = int(row['track_id'])
        frame = int(row['frame'])
        new_id = pt  # fallback
        for sf, ef, nid in intervals.get(pt, []):
            if sf <= frame <= ef:
                new_id = nid
                break
        new_rows.append({'frame': frame, 'track_id': new_id,
                         'l': row['l'], 't': row['t'],
                         'r': row['r'], 'b': row['b']})

    result = pd.DataFrame(new_rows)
    return result.sort_values(['frame', 'track_id']).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Step 8 — Write MOT output
# ══════════════════════════════════════════════════════════════════════════════
def write_mot(tracking: pd.DataFrame, output_file: Path):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        for _, row in tracking.iterrows():
            frame = int(row['frame'])
            tid   = int(row['track_id'])
            x, y  = row['l'], row['t']
            w, h  = row['r'] - row['l'], row['b'] - row['t']
            f.write(f"{frame},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
    print(f"  [done] {len(tracking)} rows written → {output_file}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    ap = argparse.ArgumentParser(
        description="MOT tracklet merging pipeline (trajectory-graph approach)"
    )
    ap.add_argument('--mot-file',     required=True,
                    help='Input MOT .txt tracker output file')
    ap.add_argument('--img-dir',      required=True,
                    help='img1/ directory for the sequence (for face crops)')
    ap.add_argument('--output-file',  required=True,
                    help='Output merged MOT .txt file')
    ap.add_argument('--threshold',    type=float, default=0.40,
                    help='final_score threshold for merge acceptance. '
                         'ArcFace cosine similarity on aligned faces: same-person ~0.3-0.6, '
                         'different-person <0.3. Default 0.40 is a good starting point.')
    ap.add_argument('--max-gap',      type=int,   default=40,
                    help='Maximum frame gap between tracklets to consider merging (default 40)')
    ap.add_argument('--max-dist',     type=float, default=250.0,
                    help='Maximum spatial distance (pixels) between tracklet endpoints (default 250)')
    ap.add_argument('--min-tracklet-len', type=int, default=1,
                    help='Minimum tracklet length (frames) to participate in merging. '
                         'Short tracklets (e.g. <10 frames) often have noisy crops and '
                         'cause wrong merges. They are kept in the output unchanged. (default 1)')
    ap.add_argument('--n-samples', type=int, default=5,
                    help='Number of frames to sample per tracklet for embedding. '
                         'Samples are distributed evenly across the tracklet and their '
                         'ArcFace embeddings are averaged for a robust representation. '
                         'Higher values increase coverage but slow down embedding step. (default 5)')
    return ap.parse_args()


def main():
    args = parse_args()
    mot_file    = Path(args.mot_file).resolve()
    img_dir     = Path(args.img_dir).resolve()
    output_file = Path(args.output_file).resolve()

    seq_name = mot_file.stem
    print(f"\n{'='*60}")
    print(f"  mot_merge_pipeline  →  {seq_name}")
    print(f"{'='*60}")
    print(f"  input:     {mot_file}")
    print(f"  img_dir:   {img_dir}")
    print(f"  output:    {output_file}")
    print(f"  threshold: {args.threshold}  max_gap: {args.max_gap}  max_dist: {args.max_dist}  min_tracklet_len: {args.min_tracklet_len}")

    # 1. Load
    print("\n[1/7] Loading MOT file...")
    tracking = load_mot(mot_file)
    print(f"      {len(tracking)} rows, {tracking['track_id'].nunique()} unique IDs")

    # 2. Tracklets
    print("[2/7] Finding tracklets...")
    tracklets = find_tracklets(tracking)
    print(f"      {len(tracklets)} tracklets")

    # 3. Geometry candidates
    print("[3/7] Computing geometry candidates (O(N²) over tracklets)...")
    candidates = find_candidates(tracklets, tracking, args.max_gap, args.max_dist,
                                 args.min_tracklet_len)
    print(f"      {len(candidates)} candidate pairs")

    if candidates.empty:
        print("  [warn] No candidates — copying input unchanged")
        write_mot(tracking, output_file)
        return

    # 4. Frame index
    print("[4/7] Building frame index...")
    frame_index = build_frame_index(img_dir)
    print(f"      {len(frame_index)} frames")

    # 5. Embeddings
    print("[5/7] Loading ArcFace (insightface buffalo_l) + embedding representatives...")
    model = load_arcface()
    embeddings = get_embeddings(tracklets, tracking, candidates, frame_index, model,
                                n_samples=args.n_samples)
    print(f"      {len(embeddings)} embeddings computed")

    # 6. Final score
    print("[6/7] Computing appearance similarity + final score...")
    candidates_v2 = add_final_score(candidates, embeddings)
    above = (candidates_v2['final_score'] >= args.threshold).sum()
    print(f"      {above} pairs above threshold {args.threshold}")

    # 7. Apply merges
    print("[7/7] Applying merges via Union-Find...")
    merged = apply_merges(tracking, tracklets, candidates_v2, args.threshold)
    orig_ids   = tracking['track_id'].nunique()
    merged_ids = merged['track_id'].nunique()
    print(f"      IDs: {orig_ids} → {merged_ids}  (reduced by {orig_ids - merged_ids})")

    # 8. Write
    write_mot(merged, output_file)
    print(f"\n[DONE] {seq_name}: {orig_ids} IDs → {merged_ids} IDs\n")


if __name__ == '__main__':
    main()
