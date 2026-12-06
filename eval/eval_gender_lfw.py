"""
eval_gender_lfw.py - Gender classification accuracy on LFW (Labeled Faces in the Wild).

Dataset : LFW, 13,233 face photos (250x250) of 5,749 people, with the public hand-checked gender
          lists (male_names.txt: 10,268 / female_names.txt: 2,965). The 4 images that appear in
          both lists are excluded. Neither model was trained on LFW.
Pipeline: exactly the live one - YuNet finds the face (the one nearest the image centre, LFW's
          convention), then each gender model classifies it. NOTHING is tuned on this data:
          both models use the preprocessing from their official code.
Reported: accuracy, balanced accuracy (LFW is 78% male, so this matters), per-class precision /
          recall / F1, confusion matrix, ms per face, and results split by face angle
          (estimated from YuNet landmarks: frontal / slightly turned / strongly turned).
Also saves example images (correct and wrong) to eval/evidence/ as a record.

  python eval/eval_gender_lfw.py                 (downloads LFW + labels to data/lfw if missing)
  python eval/eval_gender_lfw.py --lfw D:/lfw_dataset --labels D:/labels
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gender import GenderClassifier  # noqa: E402

LFW_REPO = "https://github.com/Reya-11/face-recognition-tryouts"
LABEL_URL = "https://raw.githubusercontent.com/laz08/Image-gender-classification/master/datasets/{}"
MODELS = ("insightface", "googlenet")
CLASSES = ("MALE", "FEMALE")
YAW_BINS = [("frontal (|r|<0.10)", 0.0, 0.10), ("slightly turned (0.10-0.25)", 0.10, 0.25),
            ("strongly turned (>0.25)", 0.25, 9.0)]


def get_data(lfw, labels):
    """Make sure LFW images and the two label lists exist; download them if not."""
    labels.mkdir(parents=True, exist_ok=True)
    for f in ("male_names.txt", "female_names.txt"):
        if not (labels / f).exists():
            print(f"[download] {f}")
            urllib.request.urlretrieve(LABEL_URL.format(f), labels / f)
    if not lfw.exists():
        tmp = ROOT / "data" / "_lfw_repo"
        print("[download] LFW images (~270 MB, one time)")
        try:
            subprocess.run(["git", "clone", "-q", "--depth", "1", LFW_REPO, str(tmp)], check=True)
        except Exception:
            z = ROOT / "data" / "_lfw.zip"
            urllib.request.urlretrieve(LFW_REPO + "/archive/refs/heads/main.zip", z)
            with zipfile.ZipFile(z) as f:
                f.extractall(tmp)
            z.unlink()
        src = next(tmp.rglob("lfw_dataset"))
        lfw.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(lfw))
        shutil.rmtree(tmp, ignore_errors=True)


def yaw_ratio(lm):
    """(nose_x - eye midpoint) / eye distance; 0 = frontal, sign = turn direction."""
    mid = (lm[0, 0] + lm[1, 0]) / 2
    return float((lm[2, 0] - mid) / (abs(lm[1, 0] - lm[0, 0]) + 1e-6))


def prf(gt, pr, c):
    tp = sum(g == c and p == c for g, p in zip(gt, pr))
    fp = sum(g != c and p == c for g, p in zip(gt, pr))
    fn = sum(g == c and p != c for g, p in zip(gt, pr))
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4),
            "support": sum(g == c for g in gt)}


def summarise(gt, pr):
    per = {c: prf(gt, pr, c) for c in CLASSES}
    return {"faces": len(gt),
            "accuracy": round(float(np.mean([g == p for g, p in zip(gt, pr)])), 4) if gt else None,
            "balanced_accuracy": round(float(np.mean([per[c]["recall"] for c in CLASSES])), 4),
            "macro_f1": round(float(np.mean([per[c]["f1"] for c in CLASSES])), 4),
            "per_class": per,
            "confusion": {g: {p: sum(a == g and b == p for a, b in zip(gt, pr)) for p in CLASSES + ("UNKNOWN",)}
                          for g in CLASSES}}


def evidence(rows, lfw, model, out):
    """Grid of example faces: 6 correct + 6 wrong per class, labelled with truth and prediction."""
    tiles = []
    for c in CLASSES:
        for ok in (True, False):
            pick = [r for r in rows if r["gt"] == c and (r[model] == c) == ok]
            for r in random.Random(0).sample(pick, min(6, len(pick))):
                img = cv2.imread(str(lfw / r["file"].rsplit("_", 1)[0] / r["file"]))
                x, y, w, h = map(int, r["box"])
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0) if ok else (0, 0, 255), 2)
                t = cv2.resize(img, (160, 160))
                cv2.rectangle(t, (0, 130), (160, 160), (0, 0, 0), -1)
                pm = r["p_" + model]
                conf = pm if r[model] == "MALE" else 1 - pm   # confidence in its own answer
                cv2.putText(t, f"true {c[0]} | pred {r[model][0]} ({conf:.0%})", (4, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0) if ok else (0, 0, 255), 1)
                tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros((160, 160, 3), np.uint8))
    grid = cv2.vconcat([cv2.hconcat(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(out), grid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw", type=Path, default=ROOT / "data" / "lfw" / "lfw_dataset")
    ap.add_argument("--labels", type=Path, default=ROOT / "data" / "lfw")
    ap.add_argument("--n", type=int, default=0, help="random subset (0 = all)")
    a = ap.parse_args()
    get_data(a.lfw, a.labels)

    male = set((a.labels / "male_names.txt").read_text().split())
    female = set((a.labels / "female_names.txt").read_text().split())
    both = male & female
    items = [(f, "MALE") for f in sorted(male - both)] + [(f, "FEMALE") for f in sorted(female - both)]
    if a.n:
        items = random.Random(0).sample(items, a.n)
    print(f"{len(items)} labelled images ({len(both)} ambiguous excluded)")

    yunet = cv2.FaceDetectorYN.create(str(ROOT / "models/face_detection_yunet_2023mar.onnx"), "", (250, 250), 0.7)
    clf = {m: GenderClassifier(m) for m in MODELS}
    rows, missed, times = [], 0, {m: [] for m in MODELS}
    for k, (fn, gt) in enumerate(items):
        img = cv2.imread(str(a.lfw / fn.rsplit("_", 1)[0] / fn))
        if img is None:
            continue
        yunet.setInputSize((img.shape[1], img.shape[0]))
        _, faces = yunet.detect(img)
        if faces is None:
            missed += 1
            continue
        cx, cy = img.shape[1] / 2, img.shape[0] / 2
        f = min(faces, key=lambda r: (r[0] + r[2] / 2 - cx) ** 2 + (r[1] + r[3] / 2 - cy) ** 2)
        row = {"file": fn, "gt": gt, "box": [float(v) for v in f[:4]],
               "yaw_ratio": yaw_ratio(f[4:14].reshape(5, 2))}
        for m in MODELS:
            t0 = time.perf_counter()
            label, p = clf[m].predict(img, f[:4])
            times[m].append(time.perf_counter() - t0)
            row[m], row["p_" + m] = label, round(p, 4)
        rows.append(row)
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)

    res = {"dataset": "LFW (Labeled Faces in the Wild), public gender lists",
           "images": len(items), "face_found": len(rows), "face_not_found": missed,
           "face_detector": "YuNet (same as live system)", "tuning": "none (official preprocessing)",
           "models": {}}
    gt = [r["gt"] for r in rows]
    for m in MODELS:
        s = summarise(gt, [r[m] for r in rows])
        s["ms_per_face"] = round(1000 * float(np.median(times[m])), 2)
        s["by_face_angle"] = {}
        for name, lo, hi in YAW_BINS:
            sub = [r for r in rows if lo <= abs(r["yaw_ratio"]) < hi]
            sb = summarise([r["gt"] for r in sub], [r[m] for r in sub])
            s["by_face_angle"][name] = {k: sb[k] for k in ("faces", "accuracy", "balanced_accuracy", "macro_f1")}
        res["models"][m] = s
        print(f"{m:11s} acc={s['accuracy']} balanced={s['balanced_accuracy']} macroF1={s['macro_f1']} "
              f"MALE R={s['per_class']['MALE']['recall']} FEMALE R={s['per_class']['FEMALE']['recall']} "
              f"{s['ms_per_face']} ms/face", flush=True)
        print("            by angle:", {k: v["accuracy"] for k, v in s["by_face_angle"].items()}, flush=True)

    out = ROOT / "eval" / "results_gender_lfw.json"
    out.write_text(json.dumps(res, indent=1))
    (ROOT / "eval" / "evidence").mkdir(exist_ok=True)
    for m in MODELS:
        evidence(rows, a.lfw, m, ROOT / "eval" / "evidence" / f"gender_examples_{m}.jpg")
    print(f"Saved {out} and eval/evidence/gender_examples_*.jpg")
