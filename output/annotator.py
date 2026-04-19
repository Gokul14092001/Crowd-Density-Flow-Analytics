"""
Frame Annotator
"""
import math
from typing import Dict, List

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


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


class Annotator:
    def draw(self, frame, detections, zones, frame_idx, fps):
        out = frame.copy()

        overlay = out.copy()
        for z in zones:
            if z["poly_px"] is not None:
                cv2.fillPoly(overlay, [z["poly_px"]], z["color"])
        cv2.addWeighted(overlay, 0.2, out, 0.8, 0, out)

        for z in zones:
            if z["poly_px"] is None:
                continue
            border = (0, 0, 220) if z["alert_active"] else z["color"]
            cv2.polylines(out, [z["poly_px"]], True, border, 3 if z["alert_active"] else 2)

            cx = int(z["poly_px"][:, 0].mean())
            cy = int(z["poly_px"][:, 1].mean())

            draw_text(out, f"{z['name']}: {z['smoothed']:.0f}", (cx - 60, cy - 12), color=z["color"])

            if z["alert_active"]:
                draw_text(out, "! ALERT !", (cx - 35, cy + 12), color=(0, 0, 220), bold=True)

            flow = z.get("flow", "–")
            if flow != "–":
                compass = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
                ang = compass.index(flow) * 45
                rad = math.radians(ang)
                draw_arrow(out, cx, cy + 30, math.cos(rad), -math.sin(rad), z["color"])
                draw_text(out, flow, (cx + 38, cy + 34), 0.48, z["color"])

        for det in detections:
            cv2.rectangle(out, (int(det["x1"]), int(det["y1"])),
                          (int(det["x2"]), int(det["y2"])), (0, 255, 255), 1)

        total = sum(z["smoothed"] for z in zones)
        alerts = sum(1 for z in zones if z["alert_active"])
        draw_text(out, f"Frame {frame_idx:05d} | FPS {fps:.1f} | People {total:.0f} | Alerts {alerts}", (8, 22))
        return out
