"""
YOLOv8 ONNX person detector.

Input : any BGR frame
Output: list of dicts  {x1, y1, x2, y2, confidence}

Supports two model types (auto-detected from output shape):
  - COCO-trained (80 classes): output [1, 84, 8400] — class 0 = person
  - VisDrone-trained (10 classes): output [1, 14, 8400] — class 0 = pedestrian,
    class 1 = people. Both are combined for crowd counting.
"""
import cv2
import numpy as np
import onnxruntime as ort


class Detector:
    def __init__(self, model_path: str, conf: float = 0.4, iou: float = 0.5, size: int = 640):
        self.size = size
        self.conf = conf
        self.iou = iou
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        # Auto-detect number of classes from output shape
        out_shape = self.session.get_outputs()[0].shape  # [1, 4+num_classes, anchors]
        self.num_classes = out_shape[1] - 4
        # VisDrone: class 0=pedestrian, class 1=people — both count as "person"
        # COCO:     class 0=person
        self.person_classes = [0, 1] if self.num_classes == 10 else [0]
        print(f"[Detector] Model classes={self.num_classes}, person indices={self.person_classes}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Return person detections as list of {x1,y1,x2,y2,confidence} in frame pixels."""
        h, w = frame.shape[:2]
        blob, scale, (pl, pt) = self._preprocess(frame)

        raw = self.session.run(None, {self.input_name: blob})[0]   # [1, 4+C, 8400]
        preds = raw[0].T                                           # [8400, 4+C]

        # Take max score across all person-related classes
        class_scores = np.stack([preds[:, 4 + c] for c in self.person_classes], axis=1)
        person_scores = class_scores.max(axis=1)

        mask = person_scores > self.conf
        if not mask.any():
            return []

        boxes = preds[mask, :4]   # cx, cy, w, h  (letterboxed space)
        scores = person_scores[mask]

        x1 = np.clip((boxes[:, 0] - boxes[:, 2] / 2 - pl) / scale, 0, w)
        y1 = np.clip((boxes[:, 1] - boxes[:, 3] / 2 - pt) / scale, 0, h)
        x2 = np.clip((boxes[:, 0] + boxes[:, 2] / 2 - pl) / scale, 0, w)
        y2 = np.clip((boxes[:, 1] + boxes[:, 3] / 2 - pt) / scale, 0, h)

        rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(rects, scores.tolist(), self.conf, self.iou)

        result = []
        for i in np.array(indices).flatten():
            result.append({"x1": x1[i], "y1": y1[i], "x2": x2[i], "y2": y2[i],
                           "conf": scores[i]})
        return result

    def _preprocess(self, frame):
        h, w = frame.shape[:2]
        scale = min(self.size / w, self.size / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (nw, nh))
        pl, pt = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[pt:pt + nh, pl:pl + nw] = resized
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]
        return blob, scale, (pl, pt)
