#!/usr/bin/env python3
# Soccer Ball Tracker — anti-ghost, uniform styling
# - YOLOv8 for sports ball detection
# - DeepSORT for ID consistency
# - Draw ONLY on true detections (no predictions) to avoid ghosts
# - Require k consecutive hits before showing a track
# - All balls: GREEN bbox + RED center dot
# - Optional "ACTION" label (fastest by smoothed speed), styling stays uniform

import argparse
import os
import math
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ----------------------------
# Helpers
# ----------------------------

def draw_label_box(img, x1, y1, x2, y2, text, color=(0, 255, 0), thickness=2):
    # main rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    # cyan ribbon
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    pad = 4
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 2)
    tx1, ty1 = x1, y1 - th - baseline - 6
    tx2, ty2 = x1 + tw + 2 * pad, y1
    tx1 = max(0, tx1); ty1 = max(0, ty1); tx2 = min(img.shape[1] - 1, tx2)
    cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (255, 255, 0), -1, cv2.LINE_AA)
    cv2.putText(img, text, (tx1 + pad, ty2 - 6), font, scale, (0, 0, 0), 2, cv2.LINE_AA)

def smooth_speed(px_per_frame_hist, fps):
    alpha = 0.25
    ema = 0.0
    for v in px_per_frame_hist:
        ema = alpha * v + (1 - alpha) * ema
    return ema * fps  # pixels/second

# ----------------------------
# Classification (for label only)
# ----------------------------

class ActionStationClassifier:
    """Compute per-ID motion; we will still render all balls uniformly."""
    def __init__(self, fps, action_thresh_px_s=120, stationary_thresh_px_s=40, min_frames=6):
        self.fps = fps
        self.action_thresh = action_thresh_px_s
        self.stationary_thresh = stationary_thresh_px_s
        self.min_frames = min_frames
        self.speed_hist = defaultdict(lambda: deque(maxlen=10))  # id -> px/frame
        self.status = {}  # id -> "ACTION" or "STATIONARY"

    def update(self, track_id, cx, cy, last_pos):
        if last_pos is not None:
            dx = cx - last_pos[0]
            dy = cy - last_pos[1]
            self.speed_hist[track_id].append(math.hypot(dx, dy))  # px/frame

        if len(self.speed_hist[track_id]) < self.min_frames:
            return self.status.get(track_id, "STATIONARY")

        v = smooth_speed(self.speed_hist[track_id], self.fps)  # px/s
        prev = self.status.get(track_id, "STATIONARY")
        if prev == "ACTION":
            self.status[track_id] = "STATIONARY" if v < self.stationary_thresh else "ACTION"
        else:
            self.status[track_id] = "ACTION" if v > self.action_thresh else "STATIONARY"
        return self.status[track_id]

class ActionIDLock:
    """Keep one ACTION ID stable; switch only if clearly faster (hysteresis)."""
    def __init__(self, margin=0.25):
        self.current_id = None
        self.margin = margin

    def pick(self, classifier, fps):
        speeds = {tid: smooth_speed(classifier.speed_hist[tid], fps)
                  for tid in classifier.speed_hist}
        if not speeds:
            return self.current_id
        best_id = max(speeds, key=lambda k: speeds[k])
        best_v = speeds[best_id]
        cur_v = speeds.get(self.current_id, 0.0)
        if self.current_id is None:
            self.current_id = best_id
        elif best_id != self.current_id and best_v >= (1.0 + self.margin) * cur_v:
            self.current_id = best_id
        return self.current_id

# ----------------------------
# Main processing
# ----------------------------

def process_video(
    in_path,
    out_path,
    model,
    tracker,
    conf_thres=0.15,
    imgsz=1280,
    draw_trail_len=0,           # 0 = off
    min_hits_to_show=2,         # maturity before rendering (kills ghosts)
    pred_draw_max=0,            # 0 = never draw predictions
    min_box_px=14,              # reject tiny boxes
    asp_low=0.65, asp_high=1.45,# near-square aspect ratio
    action_margin=0.25,
):
    cap = cv2.VideoCapture(in_path)
    assert cap.isOpened(), f"Cannot open video: {in_path}"
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # state
    hist = defaultdict(lambda: deque(maxlen=max(2, draw_trail_len)))
    last_pos = {}
    hit_count  = defaultdict(int)  # consecutive detection frames
    miss_count = defaultdict(int)  # consecutive miss/pred frames

    classifier = ActionStationClassifier(fps=fps)
    locker = ActionIDLock(margin=action_margin)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1) YOLO detections with simple size/aspect gating
        y = model(frame, verbose=False, imgsz=imgsz)[0]
        detections = []
        for b in y.boxes:
            cls = int(b.cls[0])
            name = model.names[cls]
            if name not in ("sports ball", "sports_ball"):
                continue
            conf = float(b.conf[0])
            if conf < conf_thres:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            pad = 3
            x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
            x2 = min(W - 1, x2 + pad); y2 = min(H - 1, y2 + pad)
            w, h = x2 - x1, y2 - y1
            if w < min_box_px or h < min_box_px:
                continue
            ratio = w / float(h + 1e-6)
            if ratio < asp_low or ratio > asp_high:
                continue
            detections.append(((x1, y1, w, h), conf, cls))

        # 2) Track
        tracks = tracker.update_tracks(detections, frame=frame)

        # 3) Update motion state using ONLY true detections
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            detected = (getattr(t, "det_conf", None) is not None) and (getattr(t, "time_since_update", 0) == 0)

            if detected:
                hit_count[tid] += 1
                miss_count[tid] = 0
                l, t_, r, b = map(int, t.to_ltrb())
                cx, cy = (l + r) // 2, (t_ + b) // 2
                classifier.update(tid, cx, cy, last_pos.get(tid))
                last_pos[tid] = (cx, cy)
                hist[tid].append((cx, cy))
            else:
                miss_count[tid] += 1
                # Do NOT update speed/trail/last_pos on predictions

        # 4) Pick one ACTION id for labeling (colors remain uniform)
        action_tid = locker.pick(classifier, fps)

        # 5) Draw — only for mature, detected tracks (no ghosts)
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            detected = (getattr(t, "det_conf", None) is not None) and (getattr(t, "time_since_update", 0) == 0)

            if not detected:
                # optionally allow a tiny grace for ACTION; default 0 to avoid ghosts
                if tid == action_tid and miss_count[tid] <= pred_draw_max:
                    pass  # still skip drawing to stay strict
                continue

            if hit_count[tid] < min_hits_to_show:
                continue  # not mature yet

            l, t_, r, b = map(int, t.to_ltrb())
            conf = float(getattr(t, "det_conf", 1.0) or 1.0)
            status = "ACTION" if tid == action_tid else "STATIONARY"

            # ALL balls: GREEN bbox + RED center dot
            draw_label_box(frame, l, t_, r, b, f"{tid} | {status} | conf={conf:.2f}",
                           color=(0, 255, 0), thickness=2)
            cx, cy = (l + r) // 2, (t_ + b) // 2
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)

            # optional trail (off by default)
            if draw_trail_len > 0 and len(hist[tid]) > 1:
                for i in range(1, len(hist[tid])):
                    cv2.line(frame, hist[tid][i - 1], hist[tid][i], (0, 0, 255), 1, cv2.LINE_AA)

        # legend
        cv2.putText(frame, "All balls: green box + red center • (no-ghost rendering)",
                    (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

    cap.release()
    out.release()

# ----------------------------
# CLI
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", required=True, help="Input video(s)")
    ap.add_argument("--out", default=None, help="Output video path (single input only)")
    ap.add_argument("--out_dir", default="outputs", help="Output dir if multiple inputs")
    ap.add_argument("--yolo", default="yolov8n.pt", help="YOLOv8 weights")
    ap.add_argument("--conf", type=float, default=0.10, help="YOLO confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    ap.add_argument("--max_age", type=int, default=20, help="DeepSORT max_age (short to avoid prediction ghosts)")
    ap.add_argument("--nn_budget", type=int, default=100, help="DeepSORT nn_budget")
    ap.add_argument("--trail", type=int, default=10, help="Trail length (0 = off)")
    ap.add_argument("--min_hits_to_show", type=int, default=2, help="Consecutive detections before drawing")
    ap.add_argument("--pred_draw_max", type=int, default=0, help="Allow drawing predictions for ACTION up to N frames (0 disables)")
    ap.add_argument("--min_box_px", type=int, default=14, help="Reject tiny detections")
    ap.add_argument("--asp_low", type=float, default=0.65, help="Aspect ratio lower bound (w/h)")
    ap.add_argument("--asp_high", type=float, default=1.45, help="Aspect ratio upper bound (w/h)")
    ap.add_argument("--action_margin", type=float, default=0.25, help="Hysteresis margin for switching ACTION label")
    args = ap.parse_args()

    model = YOLO(args.yolo)
    tracker = DeepSort(max_age=args.max_age, n_init=1, nn_budget=args.nn_budget, max_iou_distance=0.75)

    os.makedirs(args.out_dir, exist_ok=True)

    if len(args.video) == 1:
        out_path = args.out or os.path.splitext(args.video[0])[0] + "_output.mp4"
        process_video(
            args.video[0],
            out_path,
            model,
            tracker,
            conf_thres=args.conf,
            imgsz=args.imgsz,
            draw_trail_len=args.trail,
            min_hits_to_show=args.min_hits_to_show,
            pred_draw_max=args.pred_draw_max,
            min_box_px=args.min_box_px,
            asp_low=args.asp_low,
            asp_high=args.asp_high,
            action_margin=args.action_margin,
        )
        print("Saved:", out_path)
    else:
        for v in args.video:
            base = os.path.basename(os.path.splitext(v)[0])
            out_path = os.path.join(args.out_dir, base + "_output.mp4")
            process_video(
                v,
                out_path,
                model,
                tracker,
                conf_thres=args.conf,
                imgsz=args.imgsz,
                draw_trail_len=args.trail,
                min_hits_to_show=args.min_hits_to_show,
                pred_draw_max=args.pred_draw_max,
                min_box_px=args.min_box_px,
                asp_low=args.asp_low,
                asp_high=args.asp_high,
                action_margin=args.action_margin,
            )
            print("Saved:", out_path)

if __name__ == "__main__":
    main()
