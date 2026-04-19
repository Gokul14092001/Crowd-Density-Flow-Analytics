# Design Document — Crowd Density & Flow Analytics

## Detection Approach

**YOLOv8n, fine-tuned on VisDrone2019-DET, exported to ONNX.**

YOLOv8n was chosen over density-map regression (CSRNet/MCNN) for two reasons. First, it gives explicit bounding boxes, so assigning each person to a zone is a simple foot-point (bottom-centre of bbox) polygon containment test — no integration over irregular regions required. Second, the same bounding boxes feed directly into the optical flow validation, making the flow vectors interpretable against known person positions.

The trade-off: detection degrades under extreme occlusion (>50 people/m²). For typical transit-plaza footage this threshold is rarely reached, so detection is the right default.

## Pipeline Structure

The code is split into four single-responsibility files with a clear data flow:

```
detector.py  →  zones.py  →  main.py  →  annotated video + events.jsonl
```

- **detector.py** — letterbox-resize, ONNX Runtime inference, NMS, return bounding boxes.
- **zones.py** — polygon containment, EMA smoothing, Farneback optical flow per zone, alert firing.
- **main.py** — video loop, calls detector and zone manager, draws overlays, writes output.
- **dashboard.py** — reads events.jsonl and renders a live Streamlit view.

This split means each concern can be modified independently. Swapping in a density-map detector requires only changing `detector.py`; changing the alert logic requires only changing `zones.py`.

## Zone Logic

Zones are defined with **normalised [0,1] polygon coordinates** in `config/zones.yaml`, making the config resolution-independent. Each person's **foot-point** (bottom-centre of bounding box) is tested against zone polygons using a pre-computed binary mask — O(1) per person per zone.

**Temporal smoothing** uses Exponential Moving Average (EMA):
```
smoothed[t] = alpha × raw[t] + (1 − alpha) × smoothed[t−1]
```
EMA was chosen over a rolling window because it is memory-efficient and reacts proportionally to crowd surges while damping single-frame detection noise.

## Directional Flow

Farneback dense optical flow is computed on consecutive grayscale frames. The flow field is masked per zone and the mean of pixels with magnitude > 0.5 px/frame (to exclude stationary background) is converted to an 8-point compass label (N, NE, E, …). Farneback was preferred over sparse Lucas-Kanade because it works on texture-flat regions (e.g. station floors) where feature corners are sparse.

## Output Format

**Annotated video** — zone polygons overlaid with count, alert state, and a flow direction arrow, burned into every frame. This lets operators review past incidents by scrubbing the video without any external tool.

**JSON-lines event log** — each alert is one line:
```json
{"timestamp": 42.1, "zone_name": "Entrance", "measured_count": 9.4, "threshold": 8}
```
JSON-lines is appendable, greppable with `jq`, and directly importable by the Streamlit dashboard.

**Streamlit dashboard** — reads the live event log and renders a timeline chart and recent-alerts table, auto-refreshing every 3 seconds. This adds operational value without requiring the operator to replay video.

## Bonus: Adaptive Thresholds

Static thresholds in a config file are fragile — a threshold that works for a Tuesday afternoon will cause false alerts on a Friday evening rush. Adaptive thresholds solve this by learning from the video itself.

**Implementation** (in `zones.py → _apply_adaptive_thresholds`):

During the first `baseline_frames` frames (default 300 ≈ 10 s at 30 FPS), the system silently records the smoothed crowd count per zone. After the baseline window closes, it sets each zone's threshold to:

```
threshold = max(min_threshold,  mean + multiplier × std)
```

With `multiplier=2.0`, this captures the top ~2.5% of observed density as the alert condition — i.e. anything significantly above the normal baseline triggers an alert, without requiring manual calibration for every new camera or deployment.

**To enable:** set `adaptive_thresholds.enabled: true` in `config/zones.yaml`.

**Why this bonus was chosen:** It is self-contained (no extra hardware or streams), it directly improves the zone logic already present, and it produces a measurable, explainable output. An operator can see the auto-computed threshold in the terminal log and understand why it was set that way.
