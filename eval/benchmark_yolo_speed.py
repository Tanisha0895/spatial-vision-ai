"""
benchmark_yolo_speed.py - Speed of every YOLO model, measured the same way, in one session.

Same 640x480 frames, same confidence (0.45, as in the live system), median over N frames,
each model warmed up first. Close other heavy programs while it runs.

  python eval/benchmark_yolo_speed.py --voc data/voc_test/VOCdevkit/VOC2007            v8 + v9 + v10
  python eval/benchmark_yolo_speed.py --voc data/voc_test/VOCdevkit/VOC2007 --models tiny --n 50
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
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_yolo_voc import DEFAULT_VOC, expand_models  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, default=DEFAULT_VOC)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--models", nargs="+", default=["all"])
    a = ap.parse_args()

    ids = random.Random(1).sample((a.voc / "ImageSets/Main/test.txt").read_text().split(), a.n)
    frames = [cv2.resize(cv2.imread(str(a.voc / "JPEGImages" / f"{i}.jpg")), (640, 480)) for i in ids]
    out = {"frame": "640x480", "frames": a.n, "conf": 0.45, "cpu_threads": torch.get_num_threads(),
           "device": "cuda" if torch.cuda.is_available() else "cpu", "models": {}}
    for m in expand_models(a.models):
        y = YOLO(m)
        for f in frames[:5]:
            y(f, conf=0.45, verbose=False)
        t = []
        for f in frames:
            t0 = time.perf_counter()
            y(f, conf=0.45, verbose=False)
            t.append(time.perf_counter() - t0)
        ms = round(1000 * float(np.median(t)), 1)
        out["models"][Path(m).stem] = {"ms": ms, "fps": round(1000 / ms, 1)}
        print(f"{Path(m).stem:<9} {ms:7.1f} ms   {1000 / ms:5.1f} FPS", flush=True)
    p = ROOT / "eval" / "results_speed_yolo_versions.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"Saved {p}")
