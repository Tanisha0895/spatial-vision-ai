"""
benchmark_speed.py - Time per component (ms per frame) on 640x480 frames.
Close other heavy programs first, otherwise the numbers will be too slow.

  python eval/benchmark_speed.py --voc path/to/VOC2007 --n 100
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def timeit(fn, frames, warm=3):
    for f in frames[:warm]:
        fn(f)
    t = []
    for f in frames:
        t0 = time.perf_counter(); fn(f); t.append(time.perf_counter() - t0)
    return round(1000 * float(np.median(t)), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, type=Path)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    ids = random.Random(1).sample((a.voc / "ImageSets/Main/test.txt").read_text().split(), a.n)
    frames = [cv2.resize(cv2.imread(str(a.voc / "JPEGImages" / f"{i}.jpg")), (640, 480)) for i in ids]

    from ultralytics import YOLO
    from spatial_core import SpatialAI
    out = {"frame": "640x480", "frames": a.n, "cpu_threads": torch.get_num_threads(), "ms": {}}
    for m in ("yolov8n", "yolov8s", "yolov8m", "yolov8l"):
        y = YOLO(ROOT / f"{m}.pt")
        out["ms"][m] = timeit(lambda f: y(f, conf=0.45, verbose=False), frames)
        print(m, out["ms"][m], "ms", flush=True)

    ai = SpatialAI(face_dir=True, depth_model="midas")
    out["ms"]["midas_small"] = timeit(ai.depth_map, frames)
    out["ms"]["yolov8n_pose"] = timeit(lambda f: ai.face_dir.pose(f, verbose=False), frames)
    out["ms"]["yunet_face"] = timeit(ai.face_dir.faces, frames)
    out["ms"]["pipeline_full"] = timeit(ai.analyze, frames)
    fdm, ai.face_dir = ai.face_dir, None  # face direction band karke same pipeline
    out["ms"]["pipeline_no_face_dir"] = timeit(ai.analyze, frames)
    ai.face_dir = fdm
    for k in ("pipeline_no_face_dir", "pipeline_full"):
        out[f"fps_{k}"] = round(1000 / out["ms"][k], 1)
    print(json.dumps(out, indent=1))
    (ROOT / "eval/results_speed.json").write_text(json.dumps(out, indent=1))

