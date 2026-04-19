# Crowd Density & Flow Analytics

Detects and counts people in a video, tracks per-zone density with alerts, and estimates crowd movement direction per zone.

## Setup

```bash
pip install -r requirements.txt
python export_model.py          # downloads YOLOv8n and exports to models/yolov8n.onnx
```

## Run

```bash
# Basic
python main.py videos/station.mp4

# With live preview (press q to quit)
python main.py videos/station.mp4 --display

# Custom zones or output path
python main.py videos/station.mp4 --zones config/zones.yaml --out output_files/result.mp4
```

**Outputs:**
- `output_files/annotated.mp4` — annotated video with zone overlays, counts, flow arrows, alert banners
- `output_files/events.jsonl` — one JSON object per alert line
- `output_files/benchmark.json` — avg ms/frame and FPS

## Operator Dashboard

```bash
streamlit run dashboard.py
```
Opens at `http://localhost:8501` — auto-refreshes every 3 seconds.

## Configure Zones

Edit `config/zones.yaml`. Coordinates are **normalised [0–1]** so they work at any resolution:

```yaml
zones:
  - name: "Entrance"
    color: [0, 255, 0]      # BGR
    polygon:
      - [0.0, 0.0]
      - [0.33, 0.0]
      - [0.33, 1.0]
      - [0.0, 1.0]
    threshold: 8            # alert trigger count
```

Change `smoothing_alpha` (lower = smoother, slower reaction) and `alert_cooldown_seconds` at the bottom of the file.

## Fine-tuning (optional)

Open `notebooks/training_summary.ipynb` in Google Colab (free T4 GPU), run all cells to fine-tune YOLOv8n on **VisDrone** (auto-downloaded, no login required), then download `best.onnx` and place it at `models/yolov8n.onnx`.

The pre-trained ONNX model (`models/yolov8n.onnx`) included in this repo was fine-tuned on VisDrone2019-DET and achieves:
- mAP @ 0.50 : **0.282**
- Precision   : **0.409**
- Recall      : **0.312**
- CPU FPS     : **7.6** (ONNX Runtime, 640×640)

## Libraries

| Library | Purpose |
|---------|---------|
| `onnxruntime` | ONNX model inference on CPU |
| `opencv-python` | Video decode, optical flow, annotation |
| `ultralytics` | YOLOv8 export (export_model.py only) |
| `PyYAML` | Config parsing |
| `streamlit` | Operator dashboard |
