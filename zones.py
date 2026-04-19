"""
Zone logic: counting, EMA smoothing, optical flow direction, alerts,
and adaptive threshold calibration (Bonus).
"""
import math
import cv2
import numpy as np
import yaml


COMPASS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def _to_compass(dx, dy):
    angle = math.degrees(math.atan2(-dy, dx)) % 360
    return COMPASS[int((angle + 22.5) // 45) % 8]


class ZoneManager:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        self.alpha = cfg.get("smoothing_alpha", 0.3)
        self.cooldown = cfg.get("alert_cooldown_seconds", 10)

        self.zones = []
        for z in cfg["zones"]:
            self.zones.append({
                "name":      z["name"],
                "color":     tuple(z["color"]),
                "poly_norm": [tuple(p) for p in z["polygon"]],
                "threshold": z["threshold"],
                "poly_px":   None,   # filled on first frame
                "mask":      None,
                "smoothed":  0.0,
                "last_alert": -z.get("alert_cooldown_seconds", 10),  # allow first alert immediately
                "alert_active": False,
            })

        self._prev_gray = None

        # Adaptive threshold state (Bonus)
        adaptive = cfg.get("adaptive_thresholds", {})
        self._adaptive_on       = adaptive.get("enabled", False)
        self._baseline_frames   = adaptive.get("baseline_frames", 300)
        self._multiplier        = adaptive.get("multiplier", 2.0)
        self._min_threshold     = adaptive.get("min_threshold", 3)
        self._history           = {z["name"]: [] for z in self.zones}
        self._baseline_done     = False
        self._frames_seen       = 0

    # ------------------------------------------------------------------ #
    def update(self, detections: list, frame: np.ndarray, timestamp: float) -> list[dict]:
        """
        Process one frame. Returns list of new alert dicts (may be empty).

        Updates each zone's .smoothed count and .alert_active flag in place.
        """
        h, w = frame.shape[:2]
        self._ensure_geometry(h, w)

        # Count people per zone (foot-point = bottom-centre of bbox)
        raw = {z["name"]: 0 for z in self.zones}
        for det in detections:
            fx = int((det["x1"] + det["x2"]) / 2)
            fy = int(det["y2"])
            fx, fy = max(0, min(fx, w - 1)), max(0, min(fy, h - 1))
            for z in self.zones:
                if z["mask"][fy, fx]:
                    raw[z["name"]] += 1
                    break

        # EMA smoothing
        for z in self.zones:
            z["smoothed"] = self.alpha * raw[z["name"]] + (1 - self.alpha) * z["smoothed"]

        # Optical flow (Farneback) — compass direction per zone
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            for z in self.zones:
                m = z["mask"].astype(bool)
                dx, dy = flow[m, 0], flow[m, 1]
                mag = np.hypot(dx, dy)
                moving = mag > 0.5
                if moving.any():
                    z["flow"] = _to_compass(dx[moving].mean(), dy[moving].mean())
                else:
                    z["flow"] = "–"
        else:
            for z in self.zones:
                z["flow"] = "–"
        self._prev_gray = gray

        # Adaptive threshold: collect baseline, then auto-set thresholds
        if self._adaptive_on and not self._baseline_done:
            for z in self.zones:
                self._history[z["name"]].append(z["smoothed"])
            self._frames_seen += 1
            if self._frames_seen >= self._baseline_frames:
                self._apply_adaptive_thresholds()

        # Fire alerts
        alerts = []
        for z in self.zones:
            over = z["smoothed"] > z["threshold"]
            z["alert_active"] = over
            if over and (timestamp - z["last_alert"]) >= self.cooldown:
                z["last_alert"] = timestamp
                alerts.append({
                    "timestamp":      timestamp,
                    "zone_name":      z["name"],
                    "measured_count": round(z["smoothed"], 2),
                    "threshold":      z["threshold"],
                    "adaptive":       self._baseline_done,
                })
        return alerts

    def _apply_adaptive_thresholds(self):
        """Set each zone's threshold to mean + k*std of the baseline window."""
        print("\n[Adaptive] Baseline complete — auto-setting thresholds:")
        for z in self.zones:
            data = np.array(self._history[z["name"]])
            new_thresh = max(self._min_threshold,
                             data.mean() + self._multiplier * data.std())
            print(f"  {z['name']}: {z['threshold']} → {new_thresh:.1f}"
                  f"  (mean={data.mean():.1f}, std={data.std():.1f})")
            z["threshold"] = new_thresh
        self._baseline_done = True

    # ------------------------------------------------------------------ #
    def _ensure_geometry(self, h, w):
        for z in self.zones:
            if z["poly_px"] is not None:
                return
            pts = np.array([[int(x * w), int(y * h)] for x, y in z["poly_norm"]], dtype=np.int32)
            z["poly_px"] = pts
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            z["mask"] = mask
