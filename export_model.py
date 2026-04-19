#!/usr/bin/env python3
"""
Download YOLOv8n and export to ONNX.
Run this once before running main.py.

Usage:
    python export_model.py
    python export_model.py --weights runs/best.pt   # if you have fine-tuned weights
"""
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--size",    default=640, type=int)
    args = p.parse_args()

    print(f"Loading: {args.weights}")
    model = YOLO(args.weights)

    print("Exporting to ONNX …")
    out = model.export(format="onnx", imgsz=args.size, simplify=True, opset=17)

    dest = Path("models/yolov8n.onnx")
    dest.parent.mkdir(exist_ok=True)
    shutil.copy(out, dest)
    print(f"Saved to: {dest}")

if __name__ == "__main__":
    main()
