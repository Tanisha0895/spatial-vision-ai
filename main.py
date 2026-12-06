"""
main.py - Standalone version (no server). Same as the synopsis / spatial_pilot.py, upgraded.

Webcam -> YOLOv8n + MiDaS Small -> depth at the object centre -> VERY CLOSE / MID / FAR
+ 3x3 grid + face direction + voice alerts. Two windows: detections and Inferno depth heatmap.

Run:   python main.py
       python main.py --image test.jpg          (test on a photo, no webcam)
       python main.py --high 550 --low 280      (tune the distance thresholds)
       python main.py --model yolov8s.pt        (bigger model: more accurate, slower)
       python main.py --no-face-dir             (face direction off, higher FPS)
       python main.py --tts offline             (voice without internet; --tts none = silent)
       python main.py --gender-model googlenet  (other gender model; "none" = off)
       python main.py --backend onnx            (ONNX Runtime: faster; run export_onnx.py once)
Keys:  'q' quit, 's' save a screenshot of both windows to screenshots/
"""
import argparse
import time
from pathlib import Path

import cv2

from alerts import AlertManager, Speaker, build_alert
from spatial_core import THRESH_HIGH, THRESH_LOW, SpatialAI, draw, heatmap

p = argparse.ArgumentParser()
p.add_argument("--camera", default="0", help="webcam number or video file path")
p.add_argument("--image")
p.add_argument("--high", type=float, default=THRESH_HIGH)
p.add_argument("--low", type=float, default=THRESH_LOW)
p.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt / yolov8s.pt / yolov8m.pt / yolov8l.pt")
p.add_argument("--no-face-dir", action="store_true", help="turn off face direction (higher FPS)")
p.add_argument("--tts", default="auto", choices=["auto", "gtts", "offline", "none"])
p.add_argument("--gender-model", default="insightface", choices=["insightface", "googlenet", "none"])
p.add_argument("--depth", default="metric", choices=["metric", "midas"],
               help="metric = Depth Anything V2 (metres); midas = original relative depth")
p.add_argument("--backend", default="torch", choices=["torch", "onnx"],
               help="onnx = ONNX Runtime, faster on CPU (run export_onnx.py once first)")
args = p.parse_args()

ai = SpatialAI(thresh_high=args.high, thresh_low=args.low, model=args.model,
               face_dir=not args.no_face_dir,
               gender_model=None if args.gender_model == "none" else args.gender_model,
               backend=args.backend, depth_model=args.depth)

if args.image:
    frame = cv2.imread(args.image)
    dets, depth = ai.analyze(frame)
    for d in dets:
        print(d)
    print("Alert:", build_alert(dets))
    cv2.imwrite("out_detections.jpg", draw(frame, dets))
    cv2.imwrite("out_heatmap.jpg", heatmap(depth))
    print("Saved out_detections.jpg, out_heatmap.jpg")
    raise SystemExit

source = int(args.camera) if args.camera.isdigit() else args.camera
cap = cv2.VideoCapture(source)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera '{args.camera}'. Try --camera 1.")

alerts = AlertManager(Speaker(args.tts))
fps = 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Webcam disconnected / video ended.")
        break
    t0 = time.perf_counter()
    dets, depth = ai.analyze(frame)
    fps = 0.9 * fps + 0.1 / max(time.perf_counter() - t0, 1e-6)
    alert = build_alert(dets)
    alerts.update(dets, alert)

    draw(frame, dets)
    h, w = frame.shape[:2]
    if alert:
        cv2.rectangle(frame, (0, h - 34), (w, h), (0, 0, 200), -1)
        cv2.putText(frame, alert[:70], (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"FPS {fps:.1f} ({ai.device})", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    heat = heatmap(depth)
    cv2.imshow("Spatial AI - Object Detection", frame)
    cv2.imshow("Depth Map Feed", heat)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):  # record for the report: both views side by side
        Path("screenshots").mkdir(exist_ok=True)
        name = f"screenshots/standalone_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(name, cv2.hconcat([frame, cv2.resize(heat, (frame.shape[1], frame.shape[0]))]))
        print(f"[screenshot] saved {name}")
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
