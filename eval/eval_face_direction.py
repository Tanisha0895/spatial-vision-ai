"""
eval_face_direction.py - Tests face/body direction (FRONT/LEFT/RIGHT/BACK) and the face detectors.

Dataset: PASCAL VOC 2007. Human annotators labelled every person with a "pose":
         Frontal / Left / Right / Rear  -> hamara FRONT / LEFT / RIGHT / BACK
Rule: thresholds are tuned on TRAINVAL only; final numbers come from TEST (no test-set tuning).

Three methods compared:
  A. YOLOv8n-pose keypoints        (hamara final method, face_direction.py)
  B. YuNet face landmarks          (no face found -> BACK)
  C. MTCNN face landmarks          (no face found -> BACK)
Also: the "face found rate" of MTCNN / YuNet / Haar per orientation
(should be high for Frontal and close to 0 for Rear).

Usage:
  python eval/eval_face_direction.py --voc .../VOC2007 --split trainval --tune
  python eval/eval_face_direction.py --voc .../VOC2007(test) --split test
"""
import argparse
import itertools
import json
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import face_direction as fd  # noqa: E402

LABELS = ["FRONT", "LEFT", "RIGHT", "BACK"]
VOC_POSE = {"Frontal": "FRONT", "Left": "LEFT", "Right": "RIGHT", "Rear": "BACK"}
MIN_H = 100  # skip small (distant) people; a face needs ~100 px of body height


def persons(voc, split):
    for img_id in (voc / f"ImageSets/Main/{split}.txt").read_text().split():
        objs = []
        for o in ET.parse(voc / "Annotations" / f"{img_id}.xml").getroot().findall("object"):
            pose = o.find("pose").text
            if o.find("name").text != "person" or pose not in VOC_POSE or o.find("difficult").text == "1":
                continue
            b = [float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")]
            if b[3] - b[1] >= MIN_H:
                objs.append({"gt": VOC_POSE[pose], "box": b})
        if objs:
            yield img_id, objs


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def face_in_person(faces, box):
    """Most confident face inside the upper half of the person box."""
    best = None
    for f in faces:
        cx, cy = f["box"][0] + f["box"][2] / 2, f["box"][1] + f["box"][3] / 2
        if box[0] <= cx <= box[2] and box[1] <= cy <= (box[1] + box[3]) / 2:
            if best is None or f["score"] > best["score"]:
                best = f
    return best


def collect(voc, split, cache):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from facenet_pytorch import MTCNN
    from ultralytics import YOLO
    pose = YOLO("yolov8n-pose.pt")
    yunet = cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7)
    mtcnn = MTCNN(keep_all=True, device="cpu")
    haar = cv2.CascadeClassifier("models/haarcascade_frontalface_default.xml")

    rows = []
    items = list(persons(voc, split))
    for n, (img_id, objs) in enumerate(items):
        img = cv2.imread(str(voc / "JPEGImages" / f"{img_id}.jpg"))
        h, w = img.shape[:2]
        r = pose(img, conf=0.25, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        kxy = r.keypoints.xy.cpu().numpy() if len(r.boxes) else None
        kcf = r.keypoints.conf.cpu().numpy() if len(r.boxes) else None

        yunet.setInputSize((w, h))
        _, yf = yunet.detect(img)
        yfaces = [] if yf is None else [{"box": f[:4], "lm": f[4:14].reshape(5, 2), "score": float(f[14])} for f in yf]

        mb, mp, ml = mtcnn.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), landmarks=True)
        mfaces = [] if mb is None else [
            {"box": np.array([b[0], b[1], b[2] - b[0], b[3] - b[1]]), "lm": l, "score": float(p)}
            for b, p, l in zip(mb, mp, ml) if p >= 0.9]
        # MTCNN landmark order: l_eye(img-left), r_eye, nose, l_mouth, r_mouth -> same as YuNet usage

        hb = haar.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(20, 20))
        hfaces = [{"box": np.array(b, float), "score": 1.0} for b in hb] if len(hb) else []

        for o in objs:
            j = int(np.argmax([iou(o["box"], p) for p in pb])) if len(pb) else -1
            matched = j >= 0 and iou(o["box"], pb[j]) > 0.5
            rows.append({
                "gt": o["gt"],
                "kxy": kxy[j] if matched else None, "kcf": kcf[j] if matched else None,
                "yunet": face_in_person(yfaces, o["box"]),
                "mtcnn": face_in_person(mfaces, o["box"]),
                "haar": face_in_person(hfaces, o["box"]),
            })
        if (n + 1) % 100 == 0:
            print(f"  {split}: {n + 1}/{len(items)} images", flush=True)
    cache.write_bytes(pickle.dumps(rows))
    return rows


def predict(rows, method, kp_conf=fd.KP_CONF, yaw_thr=fd.YAW_THR, ear_conf=fd.EAR_CONF, lm_thr=0.25):
    out = []
    for r in rows:
        if method == "pose":
            out.append("UNKNOWN" if r["kxy"] is None else
                       fd.yaw_from_keypoints(r["kxy"], r["kcf"], kp_conf, yaw_thr, ear_conf))
        else:
            f = r[method]
            out.append("BACK" if f is None else fd.yaw_from_landmarks(f["lm"], lm_thr))
    return out


def metrics(gt, pred):
    cm = {g: {p: 0 for p in LABELS + ["UNKNOWN"]} for g in LABELS}
    for g, p in zip(gt, pred):
        cm[g][p] += 1
    per = {}
    for c in LABELS:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in LABELS if g != c)
        fn = sum(cm[c].values()) - tp
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        per[c] = {"precision": round(P, 3), "recall": round(R, 3),
                  "f1": round(2 * P * R / max(P + R, 1e-9), 3), "support": sum(cm[c].values())}
    acc = sum(cm[c][c] for c in LABELS) / max(len(gt), 1)
    return {"accuracy": round(acc, 3), "macro_f1": round(float(np.mean([per[c]["f1"] for c in LABELS])), 3),
            "per_class": per, "confusion": cm}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--params", default="eval/face_direction_params.json")
    a = ap.parse_args()

    rows = collect(a.voc, a.split, Path(f"eval/cache_facedir_{a.split}.pkl"))
    gt = [r["gt"] for r in rows]
    print(f"{len(rows)} labelled persons ({a.split})")

    if a.tune:
        best = {}
        for kc, yt, ec in itertools.product([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
                                            np.arange(0.3, 1.01, 0.1).round(2), [0.2, 0.3, 0.4, 0.5, 0.6]):
            m = metrics(gt, predict(rows, "pose", kc, yt, ec))["macro_f1"]
            if m > best.get("pose", (0,))[0]:
                best["pose"] = (m, {"kp_conf": kc, "yaw_thr": float(yt), "ear_conf": ec})
        for meth in ("yunet", "mtcnn"):
            for lt in np.arange(0.05, 0.6, 0.025).round(3):
                m = metrics(gt, predict(rows, meth, lm_thr=lt))["macro_f1"]
                if m > best.get(meth, (0,))[0]:
                    best[meth] = (m, {"lm_thr": float(lt)})
        print(json.dumps(best, indent=1))
        Path(a.params).write_text(json.dumps({k: v[1] for k, v in best.items()}, indent=1))
        raise SystemExit

    params = json.loads(Path(a.params).read_text())
    results = {"split": a.split, "persons": len(rows), "params": params, "methods": {}}
    for meth in ("pose", "yunet", "mtcnn"):
        results["methods"][meth] = metrics(gt, predict(rows, meth, **params[meth]))
        m = results["methods"][meth]
        print(f"{meth:6s} acc={m['accuracy']} macroF1={m['macro_f1']} " +
              " ".join(f"{c}:R={m['per_class'][c]['recall']}" for c in LABELS))

    # face found rate per orientation (detector behaviour)
    rate = {}
    for det in ("mtcnn", "yunet", "haar"):
        rate[det] = {c: round(float(np.mean([r[det] is not None for r in rows if r["gt"] == c])), 3) for c in LABELS}
    results["face_found_rate"] = rate
    print("face found rate:", json.dumps(rate))
    Path(f"eval/results_face_direction_{a.split}.json").write_text(json.dumps(results, indent=1))
