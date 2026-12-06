"""
spatial_core.py - The brain of the system, in one place.

main.py (standalone) and server.py (FastAPI backend) BOTH import this file, so the logic and
the output format are always identical. (The old code broke exactly here: every client/server
pair used a different JSON format.)

Detection format (the "contract" between server and client - change both together):
    {
      "label": "person",
      "conf": 0.87,
      "bbox": [x1, y1, x2, y2],
      "center": [cx, cy],
      "depth_val": 612.4,          # proximity: BIGGER = CLOSER (MiDaS raw value, or 1000 / metres)
      "meters": 0.8,               # metric mode only: distance in metres
      "status": "VERY CLOSE",      # VERY CLOSE | MID RANGE | FAR AWAY
      "sector": "LEFT",            # LEFT | AHEAD | RIGHT
      "grid": "MIDDLE-LEFT",       # 3x3 cell: TOP/MIDDLE/BOTTOM - LEFT/AHEAD/RIGHT
      "direction": "on your left", # used in the spoken sentence
      "facing": "FRONT",           # persons only: FRONT/LEFT/RIGHT/BACK/UNKNOWN
      "head": "LEVEL",             # persons only: UP/LEVEL/DOWN, or None if no face visible
      "gender": "MALE"             # persons only: MALE/FEMALE, or None if no usable face
    }
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from drawing import COLORS, draw, heatmap  # noqa: F401  (re-exported for main.py)

# Team's tuned thresholds (from server.2.py). Re-tune for your own webcam if needed.
THRESH_HIGH = 600.0  # above this = VERY CLOSE
THRESH_LOW = 300.0   # above this = MID RANGE, below = FAR AWAY
MIN_CONF = 0.45      # ignore detections below this confidence (prevents false alarms)
ROI_HALF = 15        # 30x30 pixel patch around the box centre

DIRECTIONS = {"LEFT": "on your left", "AHEAD": "ahead", "RIGHT": "on your right"}

# Metric mode (Depth Anything V2): distance limits in metres
NEAR_M = 1.2   # closer than this = VERY CLOSE (about one second of walking)
MID_M = 2.5    # closer than this = MID RANGE


def get_device():
    """Use the GPU only if it actually works (e.g. RTX 50-series + older PyTorch crashes)."""
    if torch.cuda.is_available():
        try:
            torch.nn.Conv2d(1, 1, 1).cuda()(torch.zeros(1, 1, 1, 1).cuda())
            return "cuda"
        except Exception as e:
            print(f"[device] GPU test failed ({e.__class__.__name__}), using CPU")
    return "cpu"


def onnx_path(pt_name):
    """yolov8n.pt -> <project>/yolov8n.onnx ; tells the user what to do if it is missing."""
    p = Path(__file__).parent / Path(pt_name).with_suffix(".onnx")
    if not p.exists():
        raise SystemExit(f"{p.name} not found. Run once:  python export_onnx.py   "
                         f"(or start without --backend onnx)")
    return p


class SpatialAI:
    def __init__(self, thresh_high=THRESH_HIGH, thresh_low=THRESH_LOW, min_conf=MIN_CONF,
                 model="yolov8n.pt", face_dir=True, gender_model="insightface", backend="torch",
                 depth_model="metric"):
        """backend = "torch" (PyTorch) or "onnx" (ONNX Runtime, 1.6-2.8x faster on CPU;
        run `python export_onnx.py` once to create the .onnx files).
        depth_model = "metric" (Depth Anything V2: metres, sees walls/doors as obstacles) or
                      "midas" (MiDaS Small: relative values, the original system)."""
        self.thresh_high, self.thresh_low, self.min_conf = thresh_high, thresh_low, min_conf
        self.device = get_device()
        self.backend = backend
        print(f"[init] device = {self.device}, backend = {backend}. Loading models...")

        if backend == "onnx":
            model = onnx_path(model)
        self.yolo = YOLO(model, task="detect")
        self.face_dir = None
        if face_dir:
            from face_direction import FaceDirection
            self.face_dir = FaceDirection(self.device, gender_model=gender_model, backend=backend)
        self.metric = None
        self.zones = None   # metric mode: nearest obstacle (m) on LEFT / AHEAD / RIGHT
        if depth_model == "metric":
            try:
                from depth_metric import MetricDepth
                self.metric = MetricDepth(self.device)
                print("[init] depth = Depth Anything V2 Metric (metres)")
            except Exception as e:
                print(f"[init] metric depth unavailable ({e.__class__.__name__}: {e}); using MiDaS. "
                      "Fix: pip install transformers  (and internet on the first run)")
        self.depth_model = "metric" if self.metric else "midas"
        if self.metric:
            print("[init] ready")
            return
        # ":master" + skip_validation avoids GitHub branch-check / rate-limit errors
        hub = "intel-isl/MiDaS:master"
        self.transform = torch.hub.load(
            hub, "transforms", trust_repo=True, skip_validation=True
        ).small_transform
        if backend == "onnx":
            import onnxruntime as ort
            self.midas = None
            self.midas_onnx = ort.InferenceSession(str(onnx_path("models/midas_small.pt")),
                                                   providers=ort.get_available_providers())
        else:
            self.midas = torch.hub.load(hub, "MiDaS_small", trust_repo=True, skip_validation=True)
            self.midas.to(self.device).eval()
        print("[init] ready")

    # ---------------------------------------------------------------- steps
    def depth_map(self, frame_bgr):
        """MiDaS Small: frame -> raw relative depth matrix (H x W). Bigger value = closer."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            if self.midas is None:  # ONNX Runtime
                x = self.transform(rgb).numpy()
                pred = torch.from_numpy(self.midas_onnx.run(None, {"image": x})[0])
            else:
                pred = self.midas(self.transform(rgb).to(self.device))
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=rgb.shape[:2], mode="bicubic", align_corners=False
            ).squeeze()
        return pred.cpu().numpy()

    @staticmethod
    def classify_m(m):
        if m < NEAR_M:
            return "VERY CLOSE"
        if m < MID_M:
            return "MID RANGE"
        return "FAR AWAY"

    def classify(self, v):
        if v > self.thresh_high:
            return "VERY CLOSE"
        if v >= self.thresh_low:
            return "MID RANGE"
        return "FAR AWAY"

    @staticmethod
    def sector_of(cx, width):
        return ("LEFT", "AHEAD", "RIGHT")[min(int(3 * cx / width), 2)]

    @staticmethod
    def row_of(cy, height):
        return ("TOP", "MIDDLE", "BOTTOM")[min(int(3 * cy / height), 2)]

    # ---------------------------------------------------------------- pipeline
    def analyze(self, frame_bgr, pitch=None):
        """Full pipeline on one frame. Returns (detections list, raw depth map)."""
        h, w = frame_bgr.shape[:2]
        if self.metric:
            return self._analyze_metric(frame_bgr, pitch)
        depth = self.depth_map(frame_bgr)
        result = self.yolo(frame_bgr, conf=self.min_conf, device=self.device, verbose=False)[0]

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            roi = depth[max(0, cy - ROI_HALF): cy + ROI_HALF, max(0, cx - ROI_HALF): cx + ROI_HALF]
            # median: stays stable even if some pixels are wrong (occlusion / noise)
            v = float(np.median(roi)) if roi.size else float(depth[cy, cx])
            sector = self.sector_of(cx, w)
            detections.append({
                "label": self.yolo.names[int(box.cls)],
                "conf": round(float(box.conf), 2),
                "bbox": [x1, y1, x2, y2],
                "center": [cx, cy],
                "depth_val": round(v, 1),
                "status": self.classify(v),
                "sector": sector,
                "grid": f"{self.row_of(cy, h)}-{sector}",
                "direction": DIRECTIONS[sector],
            })

        # face direction for people (FRONT/LEFT/RIGHT/BACK + UP/LEVEL/DOWN)
        people = [d for d in detections if d["label"] == "person"]
        if self.face_dir and people:
            for d, f in zip(people, self.face_dir.analyze(frame_bgr, [p["bbox"] for p in people])):
                d.update(f)
        return detections, depth

    def _analyze_metric(self, frame_bgr, pitch=None):
        """Metric mode: every named object gets its distance in metres, AND anything else in the walking
        path (walls, doors, cupboards...) is reported as an "obstacle", because YOLO knows only 80 classes."""
        from depth_metric import floor_mask, nearest_in_zones
        h, w = frame_bgr.shape[:2]
        meters = self.metric(frame_bgr)
        result = self.yolo(frame_bgr, conf=self.min_conf, device=self.device, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            roi = meters[max(0, cy - ROI_HALF): cy + ROI_HALF, max(0, cx - ROI_HALF): cx + ROI_HALF]
            m = float(np.median(roi)) if roi.size else float(meters[cy, cx])
            detections.append(self._det(self.yolo.names[int(box.cls)], float(box.conf), [x1, y1, x2, y2], m, w, h))

        # class-agnostic obstacles: nearest thing in each walking direction
        # the phone sends its tilt (pitch, degrees below the horizon): then the floor is recognised by
        # geometry and never reported as an obstacle, even when the phone looks down at it
        floor = floor_mask(meters, pitch) if pitch is not None and -10 <= pitch <= 85 else None
        self.floor_pixels = float(floor.mean()) if floor is not None else None
        zones = nearest_in_zones(meters, ignore=floor)
        band_top, band_bot = int(0.10 * h), int(0.72 * h)
        for i, sector in enumerate(("LEFT", "AHEAD", "RIGHT")):
            m = zones[sector]
            if m >= MID_M:
                continue
            named = [d for d in detections if d["sector"] == sector and abs(d["meters"] - m) < 0.5]
            if named:
                continue   # already explained by a named object (e.g. "chair")
            x1, x2 = i * w // 3, (i + 1) * w // 3 - 1
            detections.append(self._det("obstacle", 1.0, [x1, band_top, x2, band_bot], m, w, h))
        self.zones = zones

        people = [d for d in detections if d["label"] == "person"]
        if self.face_dir and people:
            for d, f in zip(people, self.face_dir.analyze(frame_bgr, [p["bbox"] for p in people])):
                d.update(f)
        return detections, 1.0 / meters   # proximity map for the heatmap (bright = close)

    def _det(self, label, conf, bbox, m, w, h):
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        sector = self.sector_of(cx, w)
        return {"label": label, "conf": round(conf, 2), "bbox": bbox, "center": [cx, cy],
                "depth_val": round(1000.0 / max(m, 0.05), 1), "meters": round(m, 2),
                "status": self.classify_m(m), "sector": sector, "grid": f"{self.row_of(cy, h)}-{sector}",
                "direction": DIRECTIONS[sector]}
