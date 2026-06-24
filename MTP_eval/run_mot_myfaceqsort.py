"""
run_mot_myfaceqsort.py

Adapts track_faces_faceqsort_shufflenet.py (RetinaFace + ShuffleFaceNet + FaceQSORTTracker)
to run over MOT-format frame directories (img1/) instead of a video file, and emit
MOT-format tracker output (frame,id,x,y,w,h,1,-1,-1,-1) per sequence — for evaluation
with eval_chokepoint.py / TrackEval, the same way as the friend's run_mot.py.

Usage:
  python3 run_mot_myfaceqsort.py \
    --mot-dir ~/trajectory_graph_demo/datasets/ChokePoint/chokepoint_mot \
    --sequence P1E_S1_C1 \
    --output-dir ~/trajectory_graph_demo/datasets/FaceQSORT_Mamba/FaceQSORT_Mamba_final/mot_results \
    --tracker-name MyFaceQSORT_ShuffleFaceNet

IMPORTANT: pass --mot-dir / --output-dir as absolute paths (or ~-paths, which the
shell expands to absolute). The original script does os.chdir() into the RetinaFace
repo at import time, so relative paths would resolve against the wrong directory.
"""
import os
import sys
import argparse
import time
import csv
import configparser
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ----------------- Paths (same as original script) -----------------
RETINAFACE_ROOT = Path("/home/pguha6/FaceTracking/RetinaFace/retinaface")
SHUFFLE_ROOT    = Path("/home/pguha6/ShuffleFaceNet_clean")
DEEPSORT_ROOT   = Path("/home/pguha6/FaceTracking")

# Make RetinaFace's internal ./weights path work (same as original)
os.chdir(str(RETINAFACE_ROOT))

sys.path.append(str(RETINAFACE_ROOT))
sys.path.append(str(SHUFFLE_ROOT))
sys.path.append(str(DEEPSORT_ROOT))

# ----------------- RetinaFace -----------------
from data import cfg_mnet
from layers.functions.prior_box import PriorBox
from models.retinaface import RetinaFace
from utils.box_utils import decode, decode_landm
from utils.nms.py_cpu_nms import py_cpu_nms

# ----------------- ShuffleFaceNet -----------------
from core import model as shufflenet_model

# ----------------- FaceQSORT -----------------
from faceqsort import FaceQSORTTracker, Detection


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RETINA_FINAL = RETINAFACE_ROOT / "mobilenet0.25_Final.pth"
SHUFFLE_CKPT = Path("/home/pguha6/ShuffleFaceNet_clean/model/CASIA_ShuffleFaceNet_20251114_232000/070.ckpt")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


# ----------------- Models (unchanged from original) -----------------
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


# ----------------- RetinaFace inference (now also decodes landmarks) -----------------
def detect_faces(net, frame_bgr, conf_thresh=0.6, nms_thresh=0.4):
    H, W = frame_bgr.shape[:2]

    img = np.float32(frame_bgr)
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        loc, conf, landms = net(img)

    priorbox = PriorBox(cfg_mnet, image_size=(H, W))
    priors = priorbox.forward().to(DEVICE)

    boxes = decode(loc.squeeze(0), priors, cfg_mnet["variance"])
    boxes = boxes * torch.tensor([W, H, W, H], device=DEVICE)
    boxes = boxes.cpu().numpy()

    landms_dec = decode_landm(landms.squeeze(0), priors, cfg_mnet["variance"])
    landms_dec = landms_dec * torch.tensor([W, H] * 5, device=DEVICE)
    landms_dec = landms_dec.cpu().numpy()

    scores = conf.squeeze(0).cpu().numpy()[:, 1]

    inds = np.where(scores > conf_thresh)[0]
    boxes = boxes[inds]
    landms_dec = landms_dec[inds]
    scores = scores[inds]

    if boxes.shape[0] == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 10), dtype=np.float32)

    dets = np.hstack((boxes, scores[:, None])).astype(np.float32)
    keep = py_cpu_nms(dets, nms_thresh)
    return dets[keep], landms_dec[keep]


# ----------------- Embedding (unchanged) -----------------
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


# ----------------- Eye-derived bbox (matches chokepoint_to_mot.py GT geometry) -----------------
def eye_bbox(lx: float, ly: float, rx: float, ry: float):
    """w=3.2*inter_eye_dist, h=4.0*inter_eye_dist, eyes positioned at h/3 from top."""
    inter = max(1.0, abs(rx - lx))
    cx = (lx + rx) / 2.0
    cy = (ly + ry) / 2.0
    w = 3.2 * inter
    h = 4.0 * inter
    x = cx - w / 2.0
    y = cy - h / 3.0
    return x, y, w, h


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


# ----------------- MOT sequence helpers -----------------
def read_seqinfo(seq_dir: Path):
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    s = cfg["Sequence"]
    return {
        "imdir": s.get("imdir", "img1"),
        "imext": s.get("imext", ".jpg"),
        "seqlength": int(s.get("seqlength")),
    }


def list_frames(img_dir: Path, imext: str):
    """Return sorted list of (frame_num, path), frame_num parsed from filename stem."""
    out = []
    for p in sorted(img_dir.glob(f"*{imext}")):
        try:
            fn = int(p.stem)
        except ValueError:
            continue
        out.append((fn, p))
    out.sort(key=lambda x: x[0])
    return out


def list_sequences(mot_dir: Path):
    return sorted([p.name for p in mot_dir.iterdir() if (p / "seqinfo.ini").exists()])


# ----------------- Per-sequence run -----------------
def run_sequence(seq_name, seq_dir, out_file, det_net, emb_net, tracker_kwargs, args):
    info = read_seqinfo(seq_dir)
    img_dir = seq_dir / info["imdir"]
    frames = list_frames(img_dir, info["imext"])

    tracker = FaceQSORTTracker(device=DEVICE, **tracker_kwargs)

    rows = 0
    eye_fallbacks = 0
    t0 = time.perf_counter()
    with open(out_file, "w", newline="") as f:
        w = csv.writer(f)
        for idx, (frame_num, img_path) in enumerate(frames, 1):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            dets, landms = detect_faces(det_net, frame, conf_thresh=args.det_thr, nms_thresh=args.nms_thr)

            tracker_dets = []
            det_xyxy = []
            det_landms = []
            for (x1, y1, x2, y2, sc), lm in zip(dets, landms):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                if x2 <= x1 + 2 or y2 <= y1 + 2:
                    continue
                crop = crop_with_margin(frame, x1, y1, x2, y2, margin=args.crop_margin)
                if crop.size == 0:
                    continue
                emb = embed_face(emb_net, crop)
                tracker_dets.append(Detection(
                    bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.float32),
                    conf=float(sc),
                    feat_bio=np.asarray(emb, dtype=np.float32),
                    feat_app=np.asarray(emb, dtype=np.float32),
                ))
                det_xyxy.append((x1, y1, x2, y2))
                det_landms.append(lm)

            tracks = tracker.update(tracker_dets)

            for trk in tracks:
                if trk["state"] != "confirmed":
                    continue
                if trk["time_since_update"] > 0:
                    continue
                tid = trk["track_id"]
                l, t, r, b = trk["bbox_xyxy"]
                l, t, r, b = float(l), float(t), float(r), float(b)

                if args.export_eye_bbox:
                    # find best-IoU-matching detection this frame to get its eye landmarks
                    best_iou = 0.0
                    best_j = -1
                    trk_box = (l, t, r, b)
                    for j, dbox in enumerate(det_xyxy):
                        iou = iou_xyxy(trk_box, dbox)
                        if iou > best_iou:
                            best_iou = iou
                            best_j = j

                    if best_j != -1 and best_iou >= args.match_iou_thr:
                        lm = det_landms[best_j]
                        lx, ly, rx, ry = float(lm[0]), float(lm[1]), float(lm[2]), float(lm[3])
                        x, y, ww, hh = eye_bbox(lx, ly, rx, ry)
                    else:
                        eye_fallbacks += 1
                        x, y, ww, hh = l, t, (r - l), (b - t)
                else:
                    x, y, ww, hh = l, t, (r - l), (b - t)

                w.writerow([frame_num, tid, f"{x:.2f}", f"{y:.2f}", f"{ww:.2f}", f"{hh:.2f}", 1, -1, -1, -1])
                rows += 1

            if idx % args.log_every == 0:
                elapsed = time.perf_counter() - t0
                print(f"  [{seq_name}] frame {idx}/{len(frames)}  fps={idx / elapsed:.2f}  wrote={rows}")

    elapsed = time.perf_counter() - t0
    fps = len(frames) / elapsed if elapsed > 0 else 0.0
    eye_note = f" eye_fallbacks={eye_fallbacks}" if args.export_eye_bbox else ""
    print(f"[{seq_name}] done: frames={len(frames)} rows={rows} time={elapsed:.1f}s fps={fps:.2f}{eye_note}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mot-dir", required=True, help="Directory containing <seq>/{img1,gt,seqinfo.ini} (absolute path)")
    ap.add_argument("--sequence", default=None, help="Single sequence name; default = all sequences in --mot-dir")
    ap.add_argument("--output-dir", required=True, help="mot_results-style output dir (absolute path)")
    ap.add_argument("--tracker-name", default="MyFaceQSORT_ShuffleFaceNet")

    ap.add_argument("--det-thr", type=float, default=0.6)
    ap.add_argument("--nms-thr", type=float, default=0.4)
    ap.add_argument("--crop-margin", type=float, default=0.15)

    ap.add_argument("--export-eye-bbox", action="store_true",
                    help="Export bboxes rebuilt from detector eye landmarks using the same "
                         "geometry as chokepoint_to_mot.py GT (w=3.2*IOD, h=4*IOD, eyes at h/3). "
                         "Use for ChokePoint; do NOT use for MovieShot (real bbox GT).")
    ap.add_argument("--match-iou-thr", type=float, default=0.3,
                    help="IoU threshold for matching a confirmed track to this frame's detection "
                         "(to retrieve its eye landmarks for --export-eye-bbox).")

    # FaceQSORTTracker params (same defaults as original script)
    ap.add_argument("--max-age", type=int, default=60)
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--lambda-bio", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=9.4877)
    ap.add_argument("--theta", type=float, default=0.2)
    ap.add_argument("--iou-thresh", type=float, default=0.3)
    ap.add_argument("--ema-momentum", type=float, default=0.9)

    ap.add_argument("--log-every", type=int, default=100)
    return ap.parse_args()


def main():
    args = parse_args()

    mot_dir = Path(args.mot_dir).resolve()
    out_dir = Path(args.output_dir).resolve() / args.tracker_name / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences = [args.sequence] if args.sequence else list_sequences(mot_dir)

    print("[INFO] device:", DEVICE)
    print("[INFO] mot_dir:", mot_dir)
    print("[INFO] output:", out_dir)
    print("[INFO] sequences:", sequences)

    det_net = load_retinaface()
    emb_net = load_shufflenet()

    tracker_kwargs = dict(
        lambda_bio=args.lambda_bio,
        w_feat=args.w_feat,
        alpha=args.alpha,
        gamma=args.gamma,
        theta=args.theta,
        iou_thresh=args.iou_thresh,
        max_age=args.max_age,
        n_init=args.n_init,
        ema_momentum=args.ema_momentum,
    )

    for seq in sequences:
        seq_dir = mot_dir / seq
        out_file = out_dir / f"{seq}.txt"
        print(f"[MOT] >>> {seq}")
        run_sequence(seq, seq_dir, out_file, det_net, emb_net, tracker_kwargs, args)

    print("[MOT] All done. Results:", out_dir)


if __name__ == "__main__":
    main()
