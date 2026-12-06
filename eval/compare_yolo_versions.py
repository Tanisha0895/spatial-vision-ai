"""
compare_yolo_versions.py - See the difference between YOLO versions on the SAME picture.

Runs several models on one image (or one webcam frame) and shows them side by side:
each panel = that model's boxes + how many objects it found + how long it took.
Saves the grid as compare_yolo_<name>.jpg (for the report / panel).

Run (from the project folder):
  python eval/compare_yolo_versions.py --image photo.jpg          YOLOv8 n/s/m/l on a photo
  python eval/compare_yolo_versions.py                            webcam: SPACE = compare, q = quit
  python eval/compare_yolo_versions.py --models tiny              v8n vs v9t vs v10n (our live size)
  python eval/compare_yolo_versions.py --models v9                YOLOv9 t/s/m/c
  python eval/compare_yolo_versions.py --models v10               YOLOv10 n/s/m/l
  python eval/compare_yolo_versions.py --models all               all 12 models (slow on CPU)
  python eval/compare_yolo_versions.py --models yolov8n.pt yolov10l.pt     any models
  python eval/compare_yolo_versions.py --camera 1                 other webcam
Models download automatically the first time.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

PRESETS = {
    "v8": ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],
    "v9": ["yolov9t.pt", "yolov9s.pt", "yolov9m.pt", "yolov9c.pt"],
    "v10": ["yolov10n.pt", "yolov10s.pt", "yolov10m.pt", "yolov10l.pt"],
    "tiny": ["yolov8n.pt", "yolov9t.pt", "yolov10n.pt"],
}
PRESETS["all"] = PRESETS["v8"] + PRESETS["v9"] + PRESETS["v10"]
CONF = 0.45  # same confidence threshold as the live system


def load_models(names):
    names = [m for n in names for m in PRESETS.get(n.lower(), [n])]
    print("Loading " + ", ".join(Path(m).stem for m in names) + " ...", flush=True)
    models = {m: YOLO(m) for m in names}
    for m in models.values():  # warm-up so the first timing is fair
        m.predict(cv2.UMat(480, 640, cv2.CV_8UC3).get(), verbose=False)
    return models


def compare(models, frame):
    """Run every model on the same frame. Returns the 2x2 grid image and a summary list."""
    h, w = frame.shape[:2]
    cols = 2 if len(models) <= 4 else 4
    panel_w = 640 if len(models) <= 4 else 420
    scale = panel_w / w
    panels, summary = [], []
    for name, model in models.items():
        model.predict(frame, conf=CONF, verbose=False)  # untimed run: removes one-time startup cost
        t0 = time.perf_counter()
        r = model.predict(frame, conf=CONF, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        img = cv2.resize(r.plot(line_width=2), (panel_w, int(h * scale)))
        labels = [model.names[int(c)] for c in r.boxes.cls]
        counts = {l: labels.count(l) for l in sorted(set(labels))}
        title = f"{Path(name).stem}  |  {len(labels)} objects  |  {ms:.0f} ms"
        cv2.rectangle(img, (0, 0), (panel_w, 34), (0, 0, 0), -1)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if panel_w >= 640 else 0.55,
                    (255, 255, 255), 2)
        panels.append(img)
        summary.append((Path(name).stem, len(labels), ms, counts))
    while len(panels) % cols:  # fill the last row with blank panels
        panels.append(panels[0] * 0)
    grid = cv2.vconcat([cv2.hconcat(panels[i:i + cols]) for i in range(0, len(panels), cols)])
    return grid, summary


def report(summary):
    print(f"\n{'Model':<9}{'Objects':>8}{'Time (ms)':>11}   What it found")
    for name, n, ms, counts in summary:
        found = ", ".join(f"{v} {k}" for k, v in counts.items()) or "-"
        print(f"{name:<9}{n:>8}{ms:>11.0f}   {found}")
    print("Bigger models usually find more (and smaller/farther) objects, but take longer.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="photo to compare on (default: webcam)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["v8"], help="model files or shortcuts: v8 v9 v10 tiny all")
    ap.add_argument("--no-window", action="store_true", help="only save the result, do not show it")
    a = ap.parse_args()
    models = load_models(a.models)
    tag = "-".join(m.lower() for m in a.models) if all(m.lower() in PRESETS for m in a.models) else "custom"

    if a.image:
        frame = cv2.imread(a.image)
        if frame is None:
            raise SystemExit(f"Could not read image: {a.image}")
        grid, summary = compare(models, frame)
        report(summary)
        out = f"compare_{tag}_{Path(a.image).stem}.jpg"
        cv2.imwrite(out, grid)
        print(f"Saved {out}")
        if not a.no_window:
            cv2.imshow("YOLO comparison  (any key to close)", grid)
            cv2.waitKey(0)
        raise SystemExit

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {a.camera}. Try --camera 1.")
    print("Webcam: press SPACE to capture and compare, q to quit.")
    shot = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        preview = frame.copy()
        cv2.putText(preview, f"SPACE = compare {len(models)} YOLO models   q = quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Webcam", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            print("Comparing... (large models are slow on CPU, wait a few seconds)", flush=True)
            grid, summary = compare(models, frame)
            report(summary)
            shot += 1
            out = f"compare_{tag}_webcam_{shot}.jpg"
            cv2.imwrite(out, grid)
            print(f"Saved {out}")
            cv2.imshow("YOLO comparison", grid)
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
