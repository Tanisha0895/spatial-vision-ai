"""
gender.py - Male / female classification of a detected face.

Two pretrained models (no training needed), both run with OpenCV's DNN module:
  * insightface (default) - InsightFace "genderage" (MobileNet, 1.3 MB, 96x96 input).
                            Preprocessing copied from InsightFace's own attribute.py:
                            crop 1.5x the face box, RGB, raw pixels (normalised inside the model).
  * googlenet             - Levi & Hassner GoogLeNet trained on Adience (ONNX Model Zoo, 24 MB,
                            224x224 input, BGR minus mean 104/117/123).

Limitations (say this to the panel): the labels are binary, apparent (perceived) gender from
the face only; a face must be visible and large enough (>= MIN_FACE px), otherwise "UNKNOWN".
Accuracy is measured in eval/eval_gender_lfw.py on LFW (13,233 faces with public gender labels).
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
MIN_FACE = 32      # face box height in pixels; smaller faces are too blurry to classify
MIN_MARGIN = 0.0   # probability margin required (|p_male - 0.5| * 2); 0 = always decide


def _crop(img, box, out_size, scale):
    """Square crop around the face-box centre, side = scale * max(w, h), resized to out_size."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = out_size / (max(w, h) * scale)
    M = np.array([[s, 0, out_size / 2 - cx * s], [0, s, out_size / 2 - cy * s]], dtype=np.float32)
    return cv2.warpAffine(img, M, (out_size, out_size), borderValue=0)


class GenderClassifier:
    def __init__(self, model="insightface"):
        self.model = model
        if model == "insightface":
            self.net = cv2.dnn.readNetFromONNX(str(HERE / "models" / "insightface_genderage.onnx"))
        elif model == "googlenet":
            self.net = cv2.dnn.readNetFromONNX(str(HERE / "models" / "gender_googlenet.onnx"))
        else:
            raise ValueError(f"unknown gender model {model}")

    def p_male(self, img_bgr, box):
        """box = (x, y, w, h) of the face. Returns probability that the face is male (0..1)."""
        if self.model == "insightface":
            crop = _crop(img_bgr, box, 96, 1.5)
            blob = cv2.dnn.blobFromImage(crop, 1.0, (96, 96), (0, 0, 0), swapRB=True)
            self.net.setInput(blob)
            out = self.net.forward()[0][:2]          # [female, male] logits, 3rd value = age
            e = np.exp(out - out.max())
            return float(e[1] / e.sum())
        crop = _crop(img_bgr, box, 224, 1.4)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (224, 224), (104, 117, 123), swapRB=False)
        self.net.setInput(blob)
        out = self.net.forward()[0]                   # [male, female] (softmax already applied)
        return float(out[0] / (out.sum() + 1e-9))

    def predict(self, img_bgr, box):
        """Returns ("MALE" | "FEMALE" | "UNKNOWN", p_male)."""
        if box[3] < MIN_FACE:
            return "UNKNOWN", 0.5
        p = self.p_male(img_bgr, box)
        if abs(p - 0.5) * 2 < MIN_MARGIN:
            return "UNKNOWN", p
        return ("MALE" if p >= 0.5 else "FEMALE"), p
