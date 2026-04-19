#!/usr/bin/env python3
"""
Crowd Density & Flow Analytics
Usage:
    python main.py <video_path>
    python main.py <video_path> --display
    python main.py <video_path> --zones config/zones.yaml --out output_files/result.mp4
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from detector import Detector
from zones import ZoneManager

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ── Annotation helpers ────────────────────────────────────────────────────── #

def draw_text(img, text, pos, scale=0.55, color=(255, 255, 255), bold=False):
    th = 2 if bold else 1
    (tw, th2), base = cv2.getTextSize(text, FONT, scale, th)
    x, y = pos
    cv2.rectangle(img, (x - 2, y - th2 - 2), (x + tw + 2, y + base + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, th, cv2.LINE_AA)


def draw_arrow(img, cx, cy, dx, dy, color):
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return
    ex = int(cx + dx / mag * 35)
    ey = int(cy + dy / mag * 35)
    cv2.arrowedLine(img, (cx, cy), (ex, ey), color, 2, tipLength=0.35)


def annotate(frame, detections, zones, frame_idx, fps):
    out = frame.copy()

    # Semi-transparent zone fills
    overlay = out.copy()
    for z in zones:
        if z["poly_px"] is not None:
            cv2.fillPoly(overlay, [z["poly_px"]], z["color"])
    cv2.addWeighted(overlay, 0.2, out, 0.8, 0, out)

    # Zone borders, labels, flow arrows
    for z in zones:
        if z["poly_px"] is None:
            continue
        border = (0, 0, 220) if z["alert_active"] else z["color"]
        thickness = 3 if z["alert_active"] else 2
        cv2.polylines(out, [z["poly_px"]], True, border, thickness)

        cx = int(z["poly_px"][:, 0].mean())
        cy = int(z["poly_px"][:, 1].mean())

        draw_text(out, f"{z['name']}: {z['smoothed']:.0f}", (cx - 60, cy - 12), color=z["color"])

        if z["alert_active"]:
            draw_text(out, f"! ALERT !", (cx - 35, cy + 12), color=(0, 0, 220), bold=True)

        flow = z.get("flow", "–")
        if flow != "–":
            # Recompute vector from compass for arrow display
            ang = ["E","NE","N","NW","W","SW","S","SE"].index(flow) * 45
            rad = math.radians(ang)
            dx, dy = math.cos(rad), -math.sin(rad)
            draw_arrow(out, cx, cy + 30, dx, dy, z["color"])
            draw_text(out, flow, (cx + 38, cy + 34), 0.48, z["color"])

    # Bounding boxes
    for det in detections:
        cv2.rectangle(out, (int(det["x1"]), int(det["y1"])),
                      (int(det["x2"]), int(det["y2"])), (0, 255, 255), 1)

    # HUD
    total = sum(z["smoothed"] for z in zones)
    alerts = sum(1 for z in zones if z["alert_active"])
    draw_text(out, f"Frame {frame_idx:05d} | FPS {fps:.1f} | People {total:.0f} | Alerts {alerts}", (8, 22))
    return out


# ── Main pipeline loop ────────────────────────────────────────────────────── #

def run(args):
    detector = Detector(args.model, conf=0.4)
    zone_mgr = ZoneManager(args.zones)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))

    log_path = Path(args.out).parent / "events.jsonl"
    log_f = open(log_path, "w")

    frame_times = []
    frame_idx = 0

    print(f"Processing: {args.video}")
    print(f"Output:     {args.out}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t0 = time.perf_counter()

        detections = detector.detect(frame)
        alerts = zone_mgr.update(detections, frame, timestamp)
        annotated = annotate(frame, detections, zone_mgr.zones, frame_idx, fps=0)

        elapsed = time.perf_counter() - t0
        frame_times.append(elapsed)
        live_fps = len(frame_times[-30:]) / sum(frame_times[-30:])

        # Re-draw HUD with live FPS
        annotated = annotate(frame, detections, zone_mgr.zones, frame_idx, live_fps)
        writer.write(annotated)

        for alert in alerts:
            log_f.write(json.dumps(alert) + "\n")
            log_f.flush()
            print(f"  [ALERT] {alert['zone_name']} count={alert['measured_count']} "
                  f"threshold={alert['threshold']} t={timestamp:.1f}s")

        if args.display:
            cv2.imshow("Crowd Analytics", cv2.resize(annotated, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_idx % 50 == 0:
            total = sum(z["smoothed"] for z in zone_mgr.zones)
            print(f"  frame {frame_idx:05d}  dets={len(detections)}  total={total:.0f}  FPS={live_fps:.1f}")

        frame_idx += 1

    cap.release()
    writer.release()
    log_f.close()
    if args.display:
        cv2.destroyAllWindows()

    # Benchmark summary
    if frame_times:
        avg_ms = 1000 * sum(frame_times) / len(frame_times)
        avg_fps = 1 / (sum(frame_times) / len(frame_times))
        print(f"\n{'='*40}")
        print(f"Frames : {len(frame_times)}")
        print(f"Avg    : {avg_ms:.1f} ms/frame  ({avg_fps:.1f} FPS)")
        print(f"Output : {args.out}")
        print(f"Log    : {log_path}")

        bench = {"frames": len(frame_times), "avg_ms": round(avg_ms, 2), "avg_fps": round(avg_fps, 2)}
        with open(Path(args.out).parent / "benchmark.json", "w") as f:
            json.dump(bench, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("video", help="Path to input video")
    p.add_argument("--model",   default="models/yolov8n.onnx")
    p.add_argument("--zones",   default="config/zones.yaml")
    p.add_argument("--out",     default="output_files/annotated.mp4")
    p.add_argument("--display", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
