import os
import sys
import argparse
import time
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ----------------- Paths -----------------
RETINAFACE_ROOT = Path("/home/pguha6/FaceTracking/RetinaFace/retinaface")
SHUFFLE_ROOT    = Path("/home/pguha6/ShuffleFaceNet_clean")
DEEPSORT_ROOT   = Path("/home/pguha6/FaceTracking")

# Make RetinaFace's internal ./weights path work
os.chdir(str(RETINAFACE_ROOT))

sys.path.append(str(RETINAFACE_ROOT))
sys.path.append(str(SHUFFLE_ROOT))
sys.path.append(str(DEEPSORT_ROOT))

# ----------------- RetinaFace -----------------
from data import cfg_mnet
from layers.functions.prior_box import PriorBox
from models.retinaface import RetinaFace
from utils.box_utils import decode
from utils.nms.py_cpu_nms import py_cpu_nms

# ----------------- ShuffleFaceNet -----------------
from core import model as shufflenet_model

# ----------------- DeepSORT -----------------
from faceqsort import FaceQSORTTracker, Detection


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RETINA_FINAL = RETINAFACE_ROOT / "mobilenet0.25_Final.pth"
SHUFFLE_CKPT = Path("/home/pguha6/ShuffleFaceNet_clean/model/CASIA_ShuffleFaceNet_20251114_232000/070.ckpt")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


# ----------------- Timing helpers -----------------
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def tic():
    _sync()
    return time.perf_counter()

def toc(t0):
    _sync()
    return time.perf_counter() - t0


# ----------------- Geometry helpers -----------------
def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


# ----------------- Models -----------------
def load_retinaface():
    net = RetinaFace(cfg=cfg_mnet, phase="test")
    net.load_state_dict(torch.load(RETINA_FINAL, map_location=DEVICE))
    net = net.to(DEVICE)
    net.eval()
    return net

def load_shufflenet():
    net = shufflenet_model.ShuffleFaceNet()
    ckpt = torch.load(SHUFFLE_CKPT, map_location=DEVICE)
    net.load_state_dict(ckpt["net_state_dict"])
    net = net.to(DEVICE)
    net.eval()
    return net


# ----------------- RetinaFace inference -----------------
def detect_faces(net, frame_bgr, conf_thresh=0.6, nms_thresh=0.4):
    H, W = frame_bgr.shape[:2]

    img = np.float32(frame_bgr)
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        loc, conf, _ = net(img)

    priorbox = PriorBox(cfg_mnet, image_size=(H, W))
    priors = priorbox.forward().to(DEVICE)

    boxes = decode(loc.squeeze(0), priors, cfg_mnet["variance"])
    boxes = boxes * torch.tensor([W, H, W, H], device=DEVICE)
    boxes = boxes.cpu().numpy()

    scores = conf.squeeze(0).cpu().numpy()[:, 1]

    inds = np.where(scores > conf_thresh)[0]
    boxes = boxes[inds]
    scores = scores[inds]

    if boxes.shape[0] == 0:
        return np.zeros((0, 5), dtype=np.float32)

    dets = np.hstack((boxes, scores[:, None])).astype(np.float32)
    keep = py_cpu_nms(dets, nms_thresh)
    return dets[keep]


# ----------------- Embedding -----------------
def embed_face(embedder, face_bgr):
    pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    x = transform(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = embedder(x)
        feat = F.normalize(feat, p=2, dim=1)
    return feat.squeeze(0).cpu().numpy().astype(np.float32)

def crop_with_margin(frame, x1, y1, x2, y2, margin=0.15):
    H, W = frame.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * margin)
    my = int(bh * margin)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(W - 1, x2 + mx)
    y2 = min(H - 1, y2 + my)
    return frame[y1:y2, x1:x2]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--csv", required=True)

    ap.add_argument("--det-thr", type=float, default=0.6)
    ap.add_argument("--nms-thr", type=float, default=0.4)

    # crowded-scene defaults
    ap.add_argument("--max-age", type=int, default=60)
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--max-cosine-distance", type=float, default=0.25)
    ap.add_argument("--nn-budget", type=int, default=200)

    ap.add_argument("--warmup-frames", type=int, default=10)
    ap.add_argument("--match-iou-thr", type=float, default=0.3)
    ap.add_argument("--crop-margin", type=float, default=0.15)
    return ap.parse_args()


def main():
    args = parse_args()

    out_dir = Path(args.csv).expanduser().parent
    runtime_csv = str(out_dir / "runtime.csv")
    var_csv = str(out_dir / "face_variation.csv")

    print("[INFO] device:", DEVICE)

    # ---- Fixed times (model load) ----
    t0 = tic()
    det_net = load_retinaface()
    t_load_retina = toc(t0)

    t1 = tic()
    emb_net = load_shufflenet()
    t_load_shuffle = toc(t1)

    print(f"[PROFILE] load_retina_s={t_load_retina:.3f}  load_shuffle_s={t_load_shuffle:.3f}")

    # ---- FaceQSORT ----
    tracker = FaceQSORTTracker(
        lambda_bio=1.0,
        w_feat=1.0,
        alpha=0.5,
        gamma=9.4877,
        theta=0.2,
        iou_thresh=0.3,
        max_age=args.max_age,
        n_init=args.n_init,
        ema_momentum=0.9,
        device=DEVICE,
    )

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] fps={fps}, W={W}, H={H}")

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 25.0,
        (W, H),
    )
    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open (mp4v).")

    # ---- CSV writers ----
    rt_f = open(runtime_csv, "w", newline="")
    rt_w = csv.writer(rt_f)
    rt_w.writerow(["frame", "F", "K", "t_det_ms", "t_emb_ms", "t_assoc_ms", "t_drawwrite_ms", "t_total_ms"])

    fv_f = open(var_csv, "w", newline="")
    fv_w = csv.writer(fv_f)
    fv_w.writerow(["frame", "track_id", "matched_iou", "area", "aspect", "emb_drift"])

    tr_f = open(args.csv, "w", newline="")
    tr_w = csv.writer(tr_f)
    tr_w.writerow(["frame", "track_id", "l", "t", "r", "b"])

    last_emb_by_tid = {}  # tid -> last embedding
    warmup_total_ms = []

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_total0 = tic()

            # ---- Detection ----
            t_det0 = tic()
            dets = detect_faces(det_net, frame, conf_thresh=args.det_thr, nms_thresh=args.nms_thr)
            t_det = toc(t_det0)

            # ---- Embedding (depends on number of faces) ----
            t_emb0 = tic()
            bbs = []
            embeds = []
            tracker_dets = []
            det_xyxy = []
            det_stats = []

            for x1, y1, x2, y2, sc in dets:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                if x2 <= x1 + 2 or y2 <= y1 + 2:
                    continue

                crop = crop_with_margin(frame, x1, y1, x2, y2, margin=args.crop_margin)
                if crop.size == 0:
                    continue

                emb = embed_face(emb_net, crop)

                w = (x2 - x1)
                h = (y2 - y1)
                area = float(w * h)
                aspect = float(w / (h + 1e-9))

                bbs.append(([x1, y1, w, h], float(sc), 0))
                embeds.append(emb)
                tracker_dets.append(Detection(bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.float32), conf=float(sc), feat_bio=np.asarray(emb, dtype=np.float32), feat_app=np.asarray(emb, dtype=np.float32)))
                det_xyxy.append((x1, y1, x2, y2))
                det_stats.append((area, aspect))

            t_emb = toc(t_emb0)

            F_faces = len(bbs)

            # ---- Association ----
            t_assoc0 = tic()
            tracks = tracker.update(tracker_dets)
            t_assoc = toc(t_assoc0)

            # ---- Draw + write ----
            t_dw0 = tic()
            K_confirmed = 0

            for trk in tracks:
                if trk["state"] != "confirmed":
                    continue
                if trk["time_since_update"] > 0:
                    continue
                K_confirmed += 1

                tid = trk["track_id"]
                l, t, r, b = trk["bbox_xyxy"]
                l, t, r, b = int(l), int(t), int(r), int(b)

                # draw
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(frame, f"ID {tid}", (l, max(0, t - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # track output
                tr_w.writerow([frame_idx, tid, l, t, r, b])

                # match track to detection (IoU) to measure variation & drift
                best_iou = 0.0
                best_j = -1
                trk_box = (l, t, r, b)
                for j, dbox in enumerate(det_xyxy):
                    iou = iou_xyxy(trk_box, dbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

                if best_j != -1 and best_iou >= args.match_iou_thr:
                    area, aspect = det_stats[best_j]
                    emb = embeds[best_j]
                    prev = last_emb_by_tid.get(tid, None)
                    if prev is None:
                        drift = 0.0
                    else:
                        drift = float(1.0 - float(np.dot(prev, emb)))  # embeddings are L2-normalized
                    last_emb_by_tid[tid] = emb
                    fv_w.writerow([frame_idx, tid, float(best_iou), area, aspect, drift])

            writer.write(frame)
            t_dw = toc(t_dw0)

            t_total = toc(t_total0)

            # warmup stats
            if frame_idx < args.warmup_frames:
                warmup_total_ms.append(t_total * 1000.0)

            # runtime log (ms)
            rt_w.writerow([
                frame_idx, F_faces, K_confirmed,
                t_det * 1000.0, t_emb * 1000.0, t_assoc * 1000.0, t_dw * 1000.0, t_total * 1000.0
            ])

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"[PROFILE] frame={frame_idx} F={F_faces} K={K_confirmed} total_ms={t_total*1000.0:.1f}")

    finally:
        cap.release()
        writer.release()
        rt_f.close()
        fv_f.close()
        tr_f.close()

    if len(warmup_total_ms) > 0:
        avg_warm = sum(warmup_total_ms) / len(warmup_total_ms)
        print(f"[PROFILE] warmup_avg_ms_first_{len(warmup_total_ms)}={avg_warm:.1f}")

    print("[DONE] Saved:", args.output)
    print("[DONE] Saved:", args.csv)
    print("[DONE] runtime:", runtime_csv)
    print("[DONE] variation:", var_csv)


if __name__ == "__main__":
    main()
