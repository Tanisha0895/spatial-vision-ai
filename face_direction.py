"""
face_direction.py - Which way is each person facing: FRONT / LEFT / RIGHT / BACK, head UP / DOWN,
and (when the face is visible) apparent gender MALE / FEMALE.

Three models, three jobs:
  1. YOLOv8n-pose   -> 17 body keypoints per person (nose, eyes, ears, shoulders...)
                       -> FRONT / LEFT / RIGHT / BACK  (also catches a person's back, and works on
                          small/distant people, because no face detector is needed)
  2. YuNet (OpenCV) -> face + 5 landmarks (2 eyes, nose, 2 mouth corners)
                       -> UP / LEVEL / DOWN  (only when the face is visible)
  3. gender.py       -> MALE / FEMALE from that face (InsightFace genderage by default)

Directions are relative to the IMAGE: "LEFT" = the person faces the left side of the image
(the same convention PASCAL VOC uses).

Algorithm (for the panel):
  BACK  : nose and both eyes hidden but ears/shoulders visible,
          OR the person's left ear appears to the image-LEFT of their right ear (back to camera)
  YAW   : r = (nose_x - ear midpoint) / (half the ear-to-ear distance)
          |r| < YAW_THR -> FRONT,  r < -YAW_THR -> LEFT,  r > YAW_THR -> RIGHT
          only one ear visible and no face -> side view on that ear's side
  PITCH : p = (nose_y - eye_y) / (mouth_y - eye_y)   [YuNet landmarks]
          p < UP_THR -> UP,  p > DOWN_THR -> DOWN,  else LEVEL
Thresholds tuned on VOC 2007 *trainval*, reported on VOC 2007 *test* (eval/eval_face_direction.py).
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

KP_CONF = 0.85  # a keypoint counts as visible above this confidence
YAW_THR = 0.7   # tuned on VOC 2007 trainval (eval/eval_face_direction.py --tune)
EAR_CONF = 0.2  # ear visibility for the one-ear profile rule
UP_THR, DOWN_THR = 0.38, 0.70  # pitch thresholds - provisional, calibrate with eval/eval_faces_laptop.py aflw

NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SHO, R_SHO = range(7)
HERE = Path(__file__).parent


def yaw_from_keypoints(xy, conf, kp_conf=KP_CONF, yaw_thr=YAW_THR, ear_conf=EAR_CONF):
    """xy: (17,2), conf: (17,) COCO keypoints of ONE person -> FRONT/LEFT/RIGHT/BACK/UNKNOWN"""
    lab = _yaw_core(xy, conf, kp_conf, yaw_thr)
    if lab == "BACK" and not (conf[[NOSE, L_EYE, R_EYE]] > kp_conf).any():
        # Profile cue: no face, but exactly ONE ear visible -> side view, not the back
        # (left ear visible = left side towards camera = facing the image LEFT)
        el, er = conf[L_EAR] > ear_conf, conf[R_EAR] > ear_conf
        if el != er:
            return "LEFT" if el else "RIGHT"
    return lab


def _yaw_core(xy, conf, kp_conf, yaw_thr):
    v = conf > kp_conf
    face_visible = v[NOSE] or v[L_EYE] or v[R_EYE]

    # Back cue: the person's LEFT ear/shoulder is on the image's LEFT -> back to the camera
    for a, b in ((L_EAR, R_EAR), (L_SHO, R_SHO)):
        if v[a] and v[b]:
            facing_camera = xy[a, 0] > xy[b, 0]
            if not facing_camera and not (v[NOSE] and v[L_EYE] and v[R_EYE]):
                return "BACK"
            break

    if not face_visible:
        return "BACK" if (v[L_EAR] or v[R_EAR] or v[L_SHO] or v[R_SHO]) else "UNKNOWN"
    if not v[NOSE]:
        # only one eye visible: that eye's side faces the camera
        return "LEFT" if v[L_EYE] and not v[R_EYE] else "RIGHT" if v[R_EYE] else "UNKNOWN"

    nx = xy[NOSE, 0]
    for a, b in ((L_EAR, R_EAR), (L_EYE, R_EYE)):  # ears first (more stable), then eyes
        if v[a] and v[b]:
            half = abs(xy[a, 0] - xy[b, 0]) / 2 + 1e-6
            r = (nx - (xy[a, 0] + xy[b, 0]) / 2) / half
            if a == L_EYE:
                r *= 0.5  # eyes sit closer to the nose than ears -> smaller scale
            if r < -yaw_thr:
                return "LEFT"
            if r > yaw_thr:
                return "RIGHT"
            return "FRONT"

    # profile: only one ear visible
    if v[L_EAR] != v[R_EAR]:
        ear_x = xy[L_EAR, 0] if v[L_EAR] else xy[R_EAR, 0]
        return "LEFT" if nx < ear_x else "RIGHT"
    return "FRONT"


def pitch_from_landmarks(lm, up_thr=UP_THR, down_thr=DOWN_THR):
    """lm: (5,2) [r_eye, l_eye, nose, r_mouth, l_mouth] (YuNet / MTCNN order) -> UP/LEVEL/DOWN"""
    eye_y = (lm[0, 1] + lm[1, 1]) / 2
    mouth_y = (lm[3, 1] + lm[4, 1]) / 2
    p = (lm[2, 1] - eye_y) / (mouth_y - eye_y + 1e-6)
    if p < up_thr:
        return "UP", p
    if p > down_thr:
        return "DOWN", p
    return "LEVEL", p


def yaw_from_landmarks(lm, thr=0.25):
    """Yaw from face landmarks (fallback): how far the nose sits from the midpoint of the eyes."""
    mid = (lm[0, 0] + lm[1, 0]) / 2
    r = (lm[2, 0] - mid) / (abs(lm[1, 0] - lm[0, 0]) + 1e-6)
    return "LEFT" if r < -thr else "RIGHT" if r > thr else "FRONT"


class FaceDirection:
    def __init__(self, device="cpu", gender_model="insightface", backend="torch"):
        """gender_model: "insightface" | "googlenet" | None (off)."""
        self.device = device
        self.gender = None
        if gender_model:
            from gender import GenderClassifier
            self.gender = GenderClassifier(gender_model)
        if backend == "onnx":
            from spatial_core import onnx_path
            self.pose = YOLO(str(onnx_path("yolov8n-pose.pt")), task="pose")
        else:
            self.pose = YOLO(str(HERE / "yolov8n-pose.pt") if (HERE / "yolov8n-pose.pt").exists()
                             else "yolov8n-pose.pt")
        self.yunet = cv2.FaceDetectorYN.create(
            str(HERE / "models" / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)

    def faces(self, frame):
        h, w = frame.shape[:2]
        self.yunet.setInputSize((w, h))
        _, f = self.yunet.detect(frame)
        return [] if f is None else [{"box": r[:4], "lm": r[4:14].reshape(5, 2), "score": r[14]}
                                     for r in f]

    def analyze(self, frame, person_boxes):
        """person_boxes: [[x1,y1,x2,y2], ...] from YOLO. Returns a list of dicts in the same order."""
        if not person_boxes:
            return []
        res = self.pose(frame, conf=0.25, device=self.device, verbose=False)[0]
        pboxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        kxy = res.keypoints.xy.cpu().numpy() if len(res.boxes) else None
        kcf = res.keypoints.conf.cpu().numpy() if len(res.boxes) and res.keypoints.conf is not None else None
        faces = self.faces(frame)

        out = []
        for b in person_boxes:
            b = np.asarray(b, float)
            d = {"facing": "UNKNOWN", "head": None, "gender": None}
            if len(pboxes):  # match pose person by IoU
                ix1, iy1 = np.maximum(b[:2], pboxes[:, :2]).T
                ix2, iy2 = np.minimum(b[2:], pboxes[:, 2:]).T
                inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                area = lambda t: (t[..., 2] - t[..., 0]) * (t[..., 3] - t[..., 1])
                ious = inter / (area(b) + area(pboxes) - inter + 1e-9)
                j = int(ious.argmax())
                if ious[j] > 0.5 and kcf is not None:
                    d["facing"] = yaw_from_keypoints(kxy[j], kcf[j])
            # face inside upper half of the person box -> pitch
            for f in faces:
                fx, fy = f["box"][0] + f["box"][2] / 2, f["box"][1] + f["box"][3] / 2
                if b[0] <= fx <= b[2] and b[1] <= fy <= (b[1] + b[3]) / 2 + 1:
                    d["head"], _ = pitch_from_landmarks(f["lm"])
                    # fallback only when keypoints gave no answer, so live behaviour matches
                    # the evaluated keypoint method (82.6% on VOC test)
                    if d["facing"] == "UNKNOWN":
                        d["facing"] = yaw_from_landmarks(f["lm"])
                    if self.gender is not None:
                        g, _ = self.gender.predict(frame, f["box"])
                        d["gender"] = None if g == "UNKNOWN" else g
                    break
            out.append(d)
        return out
