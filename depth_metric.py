"""
depth_metric.py - Distance in METRES for every pixel, from one normal camera.

Model: Depth Anything V2, Metric Indoor, Small (2024, 25 M parameters, Hugging Face
"depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"). Downloaded once (~100 MB) on first use.

Why: MiDaS (used before) only gives a RELATIVE number. A flat door 30 cm away still looked "far" to it,
so walls and doors never triggered a warning. A metric model answers "how many metres", for anything.

Optional calibration: eval/eval_distance.py measures the model against a tape measure and saves a
scale factor to depth_scale.json; it is applied automatically (cameras differ a little).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
SCALE_FILE = Path(__file__).parent / "depth_scale.json"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _allow_without_scipy_optimize():
    """transformers imports scipy.optimize (for object-detection training losses we never use).
    On Windows with Smart App Control / Device Guard, scipy's compiled file can be blocked
    ("An Application Control policy has blocked this file"). Then give transformers a harmless stand-in."""
    import sys
    import types
    try:
        import scipy.optimize  # noqa: F401
    except (ImportError, OSError):
        stub = types.ModuleType("scipy.optimize")
        stub.linear_sum_assignment = None
        sys.modules["scipy.optimize"] = stub


def load_scale():
    try:
        return float(json.loads(SCALE_FILE.read_text())["scale"])
    except Exception:
        return 1.0


class MetricDepth:
    def __init__(self, device="cpu", input_height=266, model=None):
        """input_height: model input (multiple of 14). 266 is fast on a laptop CPU; 364 or 518 = sharper."""
        _allow_without_scipy_optimize()
        from transformers import AutoModelForDepthEstimation  # only needed for this mode
        self.device = device
        self.input_height = int(round(input_height / 14) * 14)
        self.model = model if model is not None else AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
        self.model.to(device).eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.scale = load_scale()

    @torch.no_grad()
    def __call__(self, frame_bgr):
        """BGR frame -> H x W array of distances in metres."""
        h, w = frame_bgr.shape[:2]
        ih = self.input_height
        iw = int(round(w * ih / h / 14)) * 14
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        pred = self.model(pixel_values=torch.from_numpy(x).to(self.device)).predicted_depth  # (1, h', w') metres
        pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bilinear", align_corners=False)
        return pred[0, 0].clamp(min=0.05).cpu().numpy() * self.scale


CAM_HEIGHT = 1.3   # metres: phone held at chest height (change for a shorter/taller user)


def floor_mask(meters, pitch_deg, cam_height=CAM_HEIGHT, tol=0.18):
    """Which pixels are the FLOOR, using the phone's tilt (gravity sensor) and simple geometry.

    For each row of the picture we know the angle below the horizon (phone tilt + the row's angle in
    the camera's field of view), so we know how far away a flat floor would be in that row:
        distance = camera height / sin(angle below horizon)
    Pixels whose measured depth matches that floor distance are floor -> not an obstacle. A bed, table,
    step or wall does not match, so it stays an obstacle.
    """
    h, w = meters.shape
    vfov = 63.0 if h >= w else 49.0                       # typical phone camera, portrait / landscape
    f = (h / 2) / np.tan(np.radians(vfov / 2))
    theta = np.arctan((np.arange(h) + 0.5 - h / 2) / f)   # each row's angle below the optical axis
    below = np.radians(pitch_deg) + theta                 # each row's angle below the horizon
    with np.errstate(divide="ignore", invalid="ignore"):
        z = cam_height / np.sin(below) * np.cos(theta)    # floor depth along the optical axis
    z[below < np.radians(3)] = np.inf                     # at / above the horizon: no floor
    expected = z[:, None]
    return np.abs(meters - expected) < tol * expected


def nearest_in_zones(meters, band=(0.08, 0.92), percentile=8, ignore=None):
    """Nearest obstacle (metres) on the LEFT / AHEAD / RIGHT of the frame.

    ignore: pixels that are not obstacles (the floor, see floor_mask). Without the phone's tilt only the
    middle band of rows is used, because the bottom of the frame is mostly floor near the feet.
    A low percentile instead of the minimum, so a few wrong pixels never cause a warning.
    """
    h, w = meters.shape
    if ignore is None:
        band = (0.10, 0.72)
        m = meters
    else:
        m = np.where(ignore, np.inf, meters)
    rows = m[int(band[0] * h): int(band[1] * h): 2, ::2]
    out = {}
    for i, name in enumerate(("LEFT", "AHEAD", "RIGHT")):
        part = rows[:, i * rows.shape[1] // 3: (i + 1) * rows.shape[1] // 3]
        finite = part[np.isfinite(part)]
        out[name] = float(np.percentile(finite, percentile)) if finite.size > 0.02 * part.size else float("inf")
    return out
