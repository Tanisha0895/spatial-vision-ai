"""
export_onnx.py - End-Sem goal C: convert the AI models to ONNX and check they still give the same answers.

Converts:
  yolov8n.pt       -> yolov8n.onnx        (object detection)
  yolov8n-pose.pt  -> yolov8n-pose.onnx   (body keypoints for facing direction)
  MiDaS Small      -> models/midas_small.onnx  (depth)

Then checks each ONNX model against the original PyTorch model on real photos:
  * YOLO: same boxes found? (IoU-matched agreement)
  * MiDaS: depth maps nearly identical? (correlation, max error, same VERY CLOSE/MID/FAR level?)

Run once (needs internet the first time for the MiDaS code):
  python export_onnx.py
Then start the system with ONNX:
  python run.py --backend onnx
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MIDAS_ONNX = HERE / "models" / "midas_small.onnx"


def export_yolo(name):
    from ultralytics import YOLO
    out = HERE / name.replace(".pt", ".onnx")
    if out.exists():
        print(f"[export] {out.name} already exists")
        return out
    print(f"[export] {name} -> ONNX ...", flush=True)
    path = YOLO(str(HERE / name) if (HERE / name).exists() else name).export(
        format="onnx", imgsz=(480, 640), opset=17, simplify=False, dynamic=False, verbose=False)
    # (480, 640) = the webcam frame shape, so ONNX sees exactly what PyTorch sees (no extra padding)
    Path(path).replace(out) if Path(path) != out else None
    return out


def load_midas_torch():
    hub = "intel-isl/MiDaS:master"
    m = torch.hub.load(hub, "MiDaS_small", trust_repo=True, skip_validation=True).eval()
    t = torch.hub.load(hub, "transforms", trust_repo=True, skip_validation=True).small_transform
    return m, t


def export_midas():
    if MIDAS_ONNX.exists():
        print(f"[export] {MIDAS_ONNX.name} already exists")
        return MIDAS_ONNX
    print("[export] MiDaS Small -> ONNX ...", flush=True)
    m, _ = load_midas_torch()
    dummy = torch.randn(1, 3, 192, 256)
    MIDAS_ONNX.parent.mkdir(exist_ok=True)
    torch.onnx.export(m, dummy, str(MIDAS_ONNX), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["depth"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "depth": {1: "h", 2: "w"}})
    return MIDAS_ONNX


def test_images(n=30):
    """Real photos for the check: VOC test images if present, else the sample photos."""
    voc = HERE / "data" / "voc_test" / "VOCdevkit" / "VOC2007" / "JPEGImages"
    if voc.exists():
        files = sorted(voc.glob("*.jpg"))[:n]
    else:
        files = [p for p in (HERE / "test.jpg", HERE / "test2.jpg") if p.exists()]
    return [cv2.resize(cv2.imread(str(f)), (640, 480)) for f in files]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def check_yolo(pt, onnx, frames):
    from ultralytics import YOLO
    a, b = YOLO(str(HERE / pt) if (HERE / pt).exists() else pt), YOLO(str(onnx), task="pose" if "pose" in pt else "detect")
    match = total = 0
    ta, tb = [], []
    for f in frames:
        t0 = time.perf_counter(); ra = a(f, conf=0.45, verbose=False)[0]; ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); rb = b(f, conf=0.45, verbose=False)[0]; tb.append(time.perf_counter() - t0)
        boxes_b = [(bx.tolist(), int(c)) for bx, c in zip(rb.boxes.xyxy, rb.boxes.cls)]
        for bx, c in zip(ra.boxes.xyxy, ra.boxes.cls):
            total += 1
            match += any(int(c) == cb and iou(bx.tolist(), bb) > 0.9 for bb, cb in boxes_b)
        total += max(0, len(boxes_b) - len(ra.boxes))
    agree = match / max(total, 1)
    print(f"[check] {pt:<16} boxes agreeing (same class, IoU>0.9): {agree:.1%}  |  "
          f"PyTorch {1000 * np.median(ta[2:]):.0f} ms  vs  ONNX {1000 * np.median(tb[2:]):.0f} ms")
    return agree


def check_midas(frames):
    import onnxruntime as ort
    m, t = load_midas_torch()
    sess = ort.InferenceSession(str(MIDAS_ONNX), providers=["CPUExecutionProvider"])
    corr, same_level, ta, tb = [], [], [], []
    for f in frames:
        x = t(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        with torch.no_grad():
            da = m(x).numpy()
        ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        db = sess.run(None, {"image": x.numpy()})[0]
        tb.append(time.perf_counter() - t0)
        corr.append(np.corrcoef(da.ravel(), db.ravel())[0, 1])
        lv = lambda d: np.digitize(d, [300, 600])
        same_level.append(float((lv(da) == lv(db)).mean()))
    print(f"[check] MiDaS Small      depth correlation {np.mean(corr):.5f}, same proximity level "
          f"{np.mean(same_level):.2%} of pixels  |  PyTorch {1000 * np.median(ta[2:]):.0f} ms  vs  "
          f"ONNX {1000 * np.median(tb[2:]):.0f} ms")
    return np.mean(corr)


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    det = export_yolo("yolov8n.pt")
    pose = export_yolo("yolov8n-pose.pt")
    export_midas()
    frames = test_images()
    print(f"\nChecking ONNX against PyTorch on {len(frames)} photos...")
    ok = [check_yolo("yolov8n.pt", det, frames) > 0.97,
          check_yolo("yolov8n-pose.pt", pose, frames) > 0.97,
          check_midas(frames) > 0.999]
    print("\nAll ONNX models match PyTorch." if all(ok) else "\nWARNING: an ONNX model differs; use --backend torch.")
    sys.exit(0 if all(ok) else 1)
