"""
FaceQSORT (paper-faithful tracker core)
- Tracking-by-detection
- Two features from same face patch: biometric + appearance
- Cost-level fusion + spatial gating + Hungarian assignment
- Matching cascade + IoU fallback
- EMA feature memory update
- Tentative -> Confirmed tracks, delete after max_age

Ref: FaceQSORT paper (arXiv 2501.11741). See Eq (1)-(5) and feature update text.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np

from scipy.optimize import linear_sum_assignment
from device_utils import get_best_device, resolve_device


# -----------------------------
# Utilities
# -----------------------------

def _l2norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x) + eps
    return x / n


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    # 1 - cosine similarity
    a = _l2norm(a)
    b = _l2norm(b)
    return float(1.0 - np.dot(a, b))


def batch_cosine_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # A: (N,D), B: (M,D) -> (N,M) distances
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    sim = A @ B.T
    return 1.0 - sim


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    # a,b: [x1,y1,x2,y2]
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter + 1e-12
    return float(inter / union)


def to_xyah(xyxy: np.ndarray) -> np.ndarray:
    # [x1,y1,x2,y2] -> [cx, cy, a, h], a=w/h
    x1, y1, x2, y2 = xyxy.astype(np.float32)
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float32)


def to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = xyah.astype(np.float32)
    w = a * h
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float32)


# -----------------------------
# NSA Kalman Filter (DeepSORT/StrongSORT style)
# State: (cx, cy, a, h, vx, vy, va, vh)
# Measurement: (cx, cy, a, h)
# -----------------------------
class NSAKalmanFilter:
    def __init__(self):
        ndim, dt = 4, 1.0
        # Motion model
        self._motion_mat = np.eye(2 * ndim, dtype=np.float32)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        # Observation model
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float32)

        # Noise weights (tune)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement_xyah: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.zeros((8,), dtype=np.float32)
        mean[:4] = measurement_xyah
        std = np.array([
            2 * self._std_weight_position * measurement_xyah[3],
            2 * self._std_weight_position * measurement_xyah[3],
            1e-2,
            2 * self._std_weight_position * measurement_xyah[3],
            10 * self._std_weight_velocity * measurement_xyah[3],
            10 * self._std_weight_velocity * measurement_xyah[3],
            1e-5,
            10 * self._std_weight_velocity * measurement_xyah[3],
        ], dtype=np.float32)
        cov = np.diag(std * std).astype(np.float32)
        return mean, cov

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std_pos = np.array([
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ], dtype=np.float32)
        std_vel = np.array([
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ], dtype=np.float32)
        motion_cov = np.diag(np.concatenate([std_pos, std_vel]) ** 2).astype(np.float32)

        mean = self._motion_mat @ mean
        cov = self._motion_mat @ cov @ self._motion_mat.T + motion_cov
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = np.array([
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ], dtype=np.float32)
        innov_cov = np.diag(std * std).astype(np.float32)

        mean_z = self._update_mat @ mean
        cov_z = self._update_mat @ cov @ self._update_mat.T + innov_cov
        return mean_z, cov_z

    def update(self, mean: np.ndarray, cov: np.ndarray, measurement_xyah: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean_z, cov_z = self.project(mean, cov)
        # Kalman gain
        chol = np.linalg.cholesky(cov_z)
        inv = np.linalg.inv(chol).T @ np.linalg.inv(chol)
        K = cov @ self._update_mat.T @ inv
        innovation = measurement_xyah - mean_z
        new_mean = mean + K @ innovation
        new_cov = cov - K @ self._update_mat @ cov
        return new_mean.astype(np.float32), new_cov.astype(np.float32)

    def gating_distance(self, mean: np.ndarray, cov: np.ndarray, measurements_xyah: np.ndarray) -> np.ndarray:
        # Mahalanobis distance in measurement space
        mean_z, cov_z = self.project(mean, cov)
        chol = np.linalg.cholesky(cov_z)
        d = measurements_xyah - mean_z[None, :]
        z = np.linalg.solve(chol, d.T).T
        return np.sum(z * z, axis=1)


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Detection:
    bbox_xyxy: np.ndarray  # shape (4,)
    conf: float
    feat_bio: np.ndarray  # shape (Db,)
    feat_app: np.ndarray  # shape (Da,)


class TrackState:
    Tentative = 0
    Confirmed = 1
    Deleted = 2


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    feat_bio: np.ndarray
    feat_app: np.ndarray
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    state: int = TrackState.Tentative

    def to_xyxy(self) -> np.ndarray:
        return to_xyxy(self.mean[:4])


# -----------------------------
# FaceQSORT Tracker
# -----------------------------
class FaceQSORTTracker:
    """
    Cost fusion follows FaceQSORT paper (Eq 1-4):
      d_feat = w * (lambda * d_bio + (1-lambda) * d_app)
      gate by Mahalanobis distance <= gamma
      final cost = alpha * d_feat + (1-alpha) * d_spatial
      apply general threshold theta to accept matches
    """

    def __init__(
            self,
            lambda_bio: float = 0.1,  # lambda in paper: weight for biometric vs appearance
            w_feat: float = 1.0,  # w in paper (scales feature cost)
            alpha: float = 0.5,  # mix feature vs spatial cost
            gamma: float = 9.4877,  # gating threshold in chi-square space (approx df=4, 0.95)
            theta: float = 0.2,  # general association threshold
            iou_thresh: float = 0.3,  # IoU fallback threshold
            max_age: int = 100,
            n_init: int = 3,  # confirm after n_init hits
            ema_momentum: float = 0.9,  # momentum beta in EMA update
            device: Optional[str] = None
    ):
        self.device = resolve_device(device)
        self.lambda_bio = float(lambda_bio)
        self.w_feat = float(w_feat)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.iou_thresh = float(iou_thresh)
        self.max_age = int(max_age)
        self.n_init = int(n_init)
        self.ema = float(ema_momentum)

        self.kf = NSAKalmanFilter()
        self.tracks: List[Track] = []
        self._next_id = 1

    def predict(self):
        for t in self.tracks:
            if t.state == TrackState.Deleted:
                continue
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)
            t.age += 1
            t.time_since_update += 1

    def _start_track(self, det: Detection):
        mean, cov = self.kf.initiate(to_xyah(det.bbox_xyxy))
        tr = Track(
            track_id=self._next_id,
            mean=mean,
            cov=cov,
            feat_bio=_l2norm(det.feat_bio.astype(np.float32)),
            feat_app=_l2norm(det.feat_app.astype(np.float32)),
        )
        self._next_id += 1
        self.tracks.append(tr)

    def _ema_update(self, old: np.ndarray, new: np.ndarray) -> np.ndarray:
        # f <- beta f + (1-beta) f_new (then normalize)
        out = self.ema * old + (1.0 - self.ema) * new
        return _l2norm(out.astype(np.float32))

    def _confirmed_tracks(self) -> List[int]:
        return [i for i, t in enumerate(self.tracks) if t.state == TrackState.Confirmed]

    def _active_tracks(self) -> List[int]:
        return [i for i, t in enumerate(self.tracks) if t.state != TrackState.Deleted]

    def _build_cost_matrix(self, track_indices: List[int], detections: List[Detection]) -> np.ndarray:
        if len(track_indices) == 0 or len(detections) == 0:
            return np.zeros((len(track_indices), len(detections)), dtype=np.float32)

        # stack features
        Tb = np.stack([self.tracks[i].feat_bio for i in track_indices], axis=0)
        Ta = np.stack([self.tracks[i].feat_app for i in track_indices], axis=0)
        Db = np.stack([_l2norm(d.feat_bio.astype(np.float32)) for d in detections], axis=0)
        Da = np.stack([_l2norm(d.feat_app.astype(np.float32)) for d in detections], axis=0)

        d_bio = batch_cosine_distance(Tb, Db)  # (T, D)
        d_app = batch_cosine_distance(Ta, Da)

        d_feat = self.w_feat * (self.lambda_bio * d_bio + (1.0 - self.lambda_bio) * d_app)

        # spatial cost: Mahalanobis distances in measurement space
        meas = np.stack([to_xyah(d.bbox_xyxy) for d in detections], axis=0)  # (D,4)
        d_spatial = np.zeros((len(track_indices), len(detections)), dtype=np.float32)
        gated = np.zeros_like(d_spatial, dtype=bool)

        for r, ti in enumerate(track_indices):
            t = self.tracks[ti]
            gd = self.kf.gating_distance(t.mean, t.cov, meas)  # (D,)
            # Normalize gated Mahalanobis distance so it can be fused with cosine feature distance.
            d_spatial[r, :] = np.minimum(gd / (self.gamma + 1e-12), 1.0).astype(np.float32)
            gated[r, :] = gd <= self.gamma

        # set cost to inf where gated out
        cost = self.alpha * d_feat + (1.0 - self.alpha) * d_spatial
        cost[~gated] = np.inf
        return cost

    def _hungarian(self, cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if cost.size == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        finite = np.isfinite(cost)
        if not finite.any():
            return np.array([], dtype=int), np.array([], dtype=int)

        # scipy raises "cost matrix is infeasible" when a row/column is all inf.
        # Replace inf with a large finite penalty for assignment, then filter later.
        safe_cost = cost.copy()
        max_finite = float(np.max(safe_cost[finite]))
        penalty = max_finite + 1e6
        safe_cost[~finite] = penalty

        r, c = linear_sum_assignment(safe_cost)
        return r.astype(int), c.astype(int)

    def _match(self, track_indices: List[int], detections: List[Detection]) -> Tuple[
        List[Tuple[int, int]], List[int], List[int]]:
        """
        Returns:
          matches: list of (track_idx_in_tracks, det_idx)
          unmatched_tracks: list of indices in track_indices (positions)
          unmatched_dets: list of det indices
        """
        if len(track_indices) == 0:
            return [], [], list(range(len(detections)))
        if len(detections) == 0:
            return [], list(range(len(track_indices))), []

        cost = self._build_cost_matrix(track_indices, detections)
        row_ind, col_ind = self._hungarian(cost)

        matches = []
        unmatched_t = set(range(len(track_indices)))
        unmatched_d = set(range(len(detections)))

        for r, c in zip(row_ind, col_ind):
            if not np.isfinite(cost[r, c]):
                continue
            if cost[r, c] > self.theta:
                continue
            matches.append((track_indices[r], c))
            unmatched_t.discard(r)
            unmatched_d.discard(c)

        return matches, sorted(list(unmatched_t)), sorted(list(unmatched_d))

    def _iou_fallback(self, track_indices: List[int], det_indices: List[int], detections: List[Detection]) -> Tuple[
        List[Tuple[int, int]], List[int], List[int]]:
        if len(track_indices) == 0 or len(det_indices) == 0:
            return [], track_indices, det_indices

        # greedy IoU matching
        pairs = []
        for ti in track_indices:
            tb = self.tracks[ti].to_xyxy()
            for dj in det_indices:
                db = detections[dj].bbox_xyxy
                pairs.append((ti, dj, iou_xyxy(tb, db)))
        pairs.sort(key=lambda x: x[2], reverse=True)

        matched_t = set()
        matched_d = set()
        matches = []
        for ti, dj, iou in pairs:
            if iou < self.iou_thresh:
                break
            if ti in matched_t or dj in matched_d:
                continue
            matches.append((ti, dj))
            matched_t.add(ti)
            matched_d.add(dj)

        rem_t = [ti for ti in track_indices if ti not in matched_t]
        rem_d = [dj for dj in det_indices if dj not in matched_d]
        return matches, rem_t, rem_d

    def update(self, detections: List[Detection]) -> List[Dict]:
        """
        Run one frame update. Returns list of active track outputs:
          [{track_id, bbox_xyxy, state, time_since_update}, ...]
        """
        # 1) Predict
        self.predict()

        # 2) Matching cascade (recently updated first)
        # We'll cascade by time_since_update = 0..K
        active = self._active_tracks()
        # prioritize confirmed tracks first (common TbD practice)
        confirmed = [i for i in active if self.tracks[i].state == TrackState.Confirmed]
        tentative = [i for i in active if self.tracks[i].state == TrackState.Tentative]

        remaining_det = list(range(len(detections)))
        matches_all: List[Tuple[int, int]] = []

        # Cascade on confirmed tracks
        max_cascade = 5  # small cascade depth; tune if needed
        for tsu in range(max_cascade + 1):
            layer = [i for i in confirmed if self.tracks[i].time_since_update == tsu]
            if not layer or not remaining_det:
                continue
            layer_dets = [detections[j] for j in remaining_det]
            matches, um_t_pos, um_d = self._match(layer, layer_dets)

            # matches use det indices in layer_dets; map back to remaining_det
            used = set()
            for ti, local_dj in matches:
                dj = remaining_det[local_dj]
                matches_all.append((ti, dj))
                used.add(dj)

            remaining_det = [j for j in remaining_det if j not in used]

        # Match tentative tracks (if any) with remaining dets
        if tentative and remaining_det:
            tent_dets = [detections[j] for j in remaining_det]
            matches, um_t_pos, um_d = self._match(tentative, tent_dets)
            used = set()
            for ti, local_dj in matches:
                dj = remaining_det[local_dj]
                matches_all.append((ti, dj))
                used.add(dj)
            remaining_det = [j for j in remaining_det if j not in used]

        # 3) IoU fallback on remaining confirmed tracks that are unmatched this frame
        matched_track_ids = set(ti for ti, _ in matches_all)
        unmatched_confirmed = [i for i in confirmed if i not in matched_track_ids]
        if unmatched_confirmed and remaining_det:
            m_iou, rem_t, rem_d = self._iou_fallback(unmatched_confirmed, remaining_det, detections)
            matches_all.extend(m_iou)
            remaining_det = rem_d

        # 4) Apply matches: update KF + feature EMA
        for ti, dj in matches_all:
            t = self.tracks[ti]
            det = detections[dj]
            t.mean, t.cov = self.kf.update(t.mean, t.cov, to_xyah(det.bbox_xyxy))
            t.time_since_update = 0
            t.hits += 1

            # EMA update of both features (paper memory update idea)
            t.feat_bio = self._ema_update(t.feat_bio, det.feat_bio)
            t.feat_app = self._ema_update(t.feat_app, det.feat_app)

            # confirm track after n_init hits
            if t.state == TrackState.Tentative and t.hits >= self.n_init:
                t.state = TrackState.Confirmed

        # 5) Mark missed tracks and delete old ones
        for i in self._active_tracks():
            t = self.tracks[i]
            if t.time_since_update > self.max_age:
                t.state = TrackState.Deleted

        # 6) Start new tracks for unmatched detections
        for dj in remaining_det:
            self._start_track(detections[dj])

        # 7) Output active tracks (confirmed recommended)
        outputs = []
        for t in self.tracks:
            if t.state == TrackState.Deleted:
                continue
            outputs.append({
                "track_id": t.track_id,
                "bbox_xyxy": t.to_xyxy().copy(),
                "state": "confirmed" if t.state == TrackState.Confirmed else "tentative",
                "time_since_update": t.time_since_update,
            })
        return outputs
