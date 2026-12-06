"""
eval_faces_laptop.py - Tests the face detectors (MTCNN / YuNet / Haar) and UP/DOWN head direction.
Run on the LAPTOP (datasets download automatically from the internet).

  python eval/eval_faces_laptop.py wider     # face detection: Precision / Recall / F1 / speed
  python eval/eval_faces_laptop.py aflw      # orientation-wise detection + LEFT/RIGHT/UP/DOWN accuracy
                                             # + results per 15-degree yaw angle step (0-15 ... 75-90)
  python eval/eval_faces_laptop.py all

Datasets:
  WIDER FACE (val)  - 3,226 photos, ~39k faces, standard face-detection benchmark
                      http://shuoyang1213.me/WIDERFACE/
  AFLW2000-3D       - 2,000 faces, each with its true head angle (yaw/pitch)
                      http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/main.htm
If a download fails: download the zip in a browser, put it in the data/ folder
(data/WIDER_val.zip, data/wider_face_split.zip, data/AFLW2000-3D.zip) and run again.

AFLW protocol: images split in 2 halves. Even index = CALIBRATION (thresholds set here),
odd index = TEST (reported here). So no tuning happens on test data.
"""
import argparse
import json
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import face_direction as fd  # noqa: E402

DATA = ROOT / "data"
URLS = {
    "WIDER_val.zip": ["https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip"],
    "wider_face_split.zip": ["https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
                             "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip"],
    "AFLW2000-3D.zip": ["http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/Database/AFLW2000-3D.zip"],
}


def fetch(name):
    DATA.mkdir(exist_ok=True)
    z = DATA / name
    if not z.exists():
        for u in URLS[name]:
            try:
                print(f"[download] {u}")
                urllib.request.urlretrieve(u, z)
                break
            except Exception as e:
                print(f"  failed: {e}")
                z.unlink(missing_ok=True)
        else:
            raise SystemExit(f"{name} could not be downloaded. Download it in a browser and save it as {z}")
    out = DATA / name.replace(".zip", "")
    if not out.exists():
        print(f"[unzip] {name}")
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    return out


# ------------------------------------------------------------------ detectors
class Detectors:
    def __init__(self):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(keep_all=True, device="cpu")
        self.yunet = cv2.FaceDetectorYN.create(str(ROOT / "models/face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)
        self.haar = cv2.CascadeClassifier(str(ROOT / "models/haarcascade_frontalface_default.xml"))

    def run(self, name, img):
        """Returns list of (x, y, w, h, score, landmarks or None)"""
        h, w = img.shape[:2]
        if name == "mtcnn":
            b, p, l = self.mtcnn.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), landmarks=True)
            return [] if b is None else [(x1, y1, x2 - x1, y2 - y1, s, lm) for (x1, y1, x2, y2), s, lm in zip(b, p, l) if s >= 0.9]
        if name == "yunet":
            self.yunet.setInputSize((w, h))
            _, f = self.yunet.detect(img)
            return [] if f is None else [(*r[:4], r[14], r[4:14].reshape(5, 2)) for r in f]
        b = self.haar.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(20, 20))
        return [(*r, 1.0, None) for r in b] if len(b) else []


def iou_xywh(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


# ------------------------------------------------------------------ WIDER FACE
def wider(n, min_h):
    imgs = fetch("WIDER_val.zip")
    split = fetch("wider_face_split.zip")
    gt_file = next(split.rglob("wider_face_val_bbx_gt.txt"))
    lines = gt_file.read_text().split("\n")
    items, i = [], 0
    while i < len(lines) and lines[i].strip():
        name, k = lines[i].strip(), int(lines[i + 1])
        boxes = [list(map(int, l.split()[:10])) for l in lines[i + 2: i + 2 + max(k, 1)]] if k else []
        items.append((name, [(b[0], b[1], b[2], b[3], b[7]) for b in boxes]))  # x y w h invalid
        i += 2 + max(k, 1)
    items = random.Random(0).sample(items, min(n, len(items)))
    img_dir = next(imgs.rglob("images"))
    det = Detectors()
    res = {}
    for name in ("mtcnn", "yunet", "haar"):
        TP = FP = FN = 0; times = []
        for fn, gts in items:
            img = cv2.imread(str(img_dir / fn))
            t0 = time.perf_counter(); dets = det.run(name, img); times.append(time.perf_counter() - t0)
            # ignore: invalid faces, and faces smaller than min_h (distant faces do not matter for navigation)
            valid = [g for g in gts if not g[4] and g[3] >= min_h]
            ignore = [g for g in gts if g[4] or g[3] < min_h]
            used = set()
            for d in sorted(dets, key=lambda d: -d[4]):
                ious = [iou_xywh(d, g) if j not in used else 0 for j, g in enumerate(valid)]
                if ious and max(ious) >= 0.5:
                    used.add(int(np.argmax(ious))); TP += 1
                elif d[3] < min_h or any(iou_xywh(d, g) >= 0.5 for g in ignore):
                    continue  # detection on a small / ignored face -> neither TP nor FP
                else:
                    FP += 1
            FN += len(valid) - len(used)
        P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
        res[name] = {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / max(P + R, 1e-9), 3),
                     "TP": TP, "FP": FP, "FN": FN, "ms_per_image": round(1000 * float(np.median(times)), 1)}
        print(name, res[name], flush=True)
    return {"dataset": "WIDER FACE val", "images": len(items), "min_face_height_px": min_h, "results": res}


# ------------------------------------------------------------------ AFLW2000
def aflw(yaw_bin=20.0, pitch_bin=15.0):
    from scipy.io import loadmat
    root = fetch("AFLW2000-3D.zip")
    mats = sorted(root.rglob("*.mat"))
    det = Detectors()
    from ultralytics import YOLO
    pose = YOLO(str(ROOT / "yolov8n-pose.pt") if (ROOT / "yolov8n-pose.pt").exists() else "yolov8n-pose.pt")
    rows = []
    for k, m in enumerate(mats):
        mat = loadmat(m)
        pitch, yaw = np.degrees(mat["Pose_Para"][0][:2])
        if abs(yaw) > 99 or abs(pitch) > 99:  # standard filter (some labels are broken)
            continue
        pts = mat["pt2d"]  # 2 x 68 ground-truth landmarks -> face region
        gt_box = (pts[0].min(), pts[1].min(), np.ptp(pts[0]), np.ptp(pts[1]))
        img = cv2.imread(str(m.with_suffix(".jpg")))
        row = {"yaw": float(yaw), "pitch": float(pitch), "half": "calib" if k % 2 == 0 else "test"}
        for name in ("mtcnn", "yunet", "haar"):
            ds = [d for d in det.run(name, img) if iou_xywh(d, gt_box) > 0.3]
            best = max(ds, key=lambda d: d[4]) if ds else None
            row[name] = None if best is None else (None if best[5] is None else np.asarray(best[5]).tolist())
            row[name + "_found"] = best is not None
            row[name + "_box"] = None if best is None else [float(v) for v in best[:4]]
        # our live direction method (YOLOv8n-pose keypoints), on the largest person found
        r = pose(img, conf=0.25, verbose=False)[0]
        if len(r.boxes):
            j = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in r.boxes.xyxy.cpu().numpy()]))
            row["pose_dir"] = fd.yaw_from_keypoints(r.keypoints.xy.cpu().numpy()[j], r.keypoints.conf.cpu().numpy()[j])
        else:
            row["pose_dir"] = "UNKNOWN"
        row["file"] = str(m.with_suffix(".jpg"))
        rows.append(row)
        if (k + 1) % 200 == 0:
            print(f"  aflw {k + 1}/{len(mats)}", flush=True)

    def ratios(lm):
        lm = np.asarray(lm)
        mid = (lm[0, 0] + lm[1, 0]) / 2
        yr = (lm[2, 0] - mid) / (abs(lm[1, 0] - lm[0, 0]) + 1e-6)
        _, pr = fd.pitch_from_landmarks(lm)
        return yr, pr

    def gt_cls(r, sign_y, sign_p):
        y, p = sign_y * r["yaw"], sign_p * r["pitch"]
        yc = "FRONT" if abs(y) <= yaw_bin else ("LEFT" if y < 0 else "RIGHT")
        pc = "LEVEL" if abs(p) <= pitch_bin else ("UP" if p > 0 else "DOWN")
        return yc, pc

    def f1(gt, pr, labels):
        out = []
        for c in labels:
            tp = sum(g == c and p == c for g, p in zip(gt, pr)); fp = sum(g != c and p == c for g, p in zip(gt, pr))
            fn = sum(g == c and p != c for g, p in zip(gt, pr))
            P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); out.append((c, P, R, 2 * P * R / max(P + R, 1e-9)))
        return out

    report = {"dataset": "AFLW2000-3D", "faces": len(rows), "bins": {"yaw_deg": yaw_bin, "pitch_deg": pitch_bin}}
    # 1) orientation-wise detection rate (which detector works for which direction)
    bins = {"FRONT": lambda r: abs(r["yaw"]) <= yaw_bin and abs(r["pitch"]) <= pitch_bin,
            "SIDE (|yaw|>20)": lambda r: abs(r["yaw"]) > yaw_bin, "PROFILE (|yaw|>60)": lambda r: abs(r["yaw"]) > 60,
            "TILTED (|pitch|>15)": lambda r: abs(r["pitch"]) > pitch_bin}
    report["detection_rate"] = {d: {b: round(float(np.mean([r[d + "_found"] for r in rows if f(r)] or [0])), 3)
                                    for b, f in bins.items()} for d in ("mtcnn", "yunet", "haar")}
    report["bin_counts"] = {b: sum(1 for r in rows if f(r)) for b, f in bins.items()}

    # 2) direction accuracy from landmarks (MTCNN & YuNet), calibrate on even half, test on odd half
    report["direction"] = {}
    for d in ("yunet", "mtcnn"):
        cal = [r for r in rows if r["half"] == "calib" and r[d]]
        tst = [r for r in rows if r["half"] == "test" and r[d]]
        # dataset angle sign convention (1 bit) decided on the calibration half
        yr_c = np.array([ratios(r[d])[0] for r in cal]); pr_c = np.array([ratios(r[d])[1] for r in cal])
        sy = 1 if np.corrcoef(yr_c, [r["yaw"] for r in cal])[0, 1] > 0 else -1
        sp = -1 if np.corrcoef(pr_c, [r["pitch"] for r in cal])[0, 1] > 0 else 1  # ratio badhe = DOWN
        best_y = max(np.arange(0.05, 0.6, 0.01), key=lambda t: np.mean([f for *_, f in f1(
            [gt_cls(r, sy, sp)[0] for r in cal], ["LEFT" if v < -t else "RIGHT" if v > t else "FRONT" for v in yr_c],
            ["FRONT", "LEFT", "RIGHT"])]))
        best_p, best_s = (fd.UP_THR, fd.DOWN_THR), -1
        for u in np.arange(0.2, 0.6, 0.01):
            for dn in np.arange(u + 0.05, 0.95, 0.01):
                s = np.mean([f for *_, f in f1([gt_cls(r, sy, sp)[1] for r in cal],
                            ["UP" if v < u else "DOWN" if v > dn else "LEVEL" for v in pr_c], ["LEVEL", "UP", "DOWN"])])
                if s > best_s:
                    best_s, best_p = s, (round(float(u), 2), round(float(dn), 2))
        yr_t = [ratios(r[d])[0] for r in tst]; pr_t = [ratios(r[d])[1] for r in tst]
        ygt = [gt_cls(r, sy, sp)[0] for r in tst]; pgt = [gt_cls(r, sy, sp)[1] for r in tst]
        ypr = ["LEFT" if v < -best_y else "RIGHT" if v > best_y else "FRONT" for v in yr_t]
        ppr = ["UP" if v < best_p[0] else "DOWN" if v > best_p[1] else "LEVEL" for v in pr_t]
        report["direction"][d] = {
            "test_faces": len(tst), "yaw_thr": round(float(best_y), 2), "pitch_thr (UP_THR, DOWN_THR)": best_p,
            "yaw_accuracy": round(float(np.mean([a == b for a, b in zip(ygt, ypr)])), 3),
            "pitch_accuracy": round(float(np.mean([a == b for a, b in zip(pgt, ppr)])), 3),
            "yaw_per_class": {c: {"P": round(P, 3), "R": round(R, 3), "F1": round(F, 3)} for c, P, R, F in f1(ygt, ypr, ["FRONT", "LEFT", "RIGHT"])},
            "pitch_per_class": {c: {"P": round(P, 3), "R": round(R, 3), "F1": round(F, 3)} for c, P, R, F in f1(pgt, ppr, ["LEVEL", "UP", "DOWN"])},
        }
        print(d, json.dumps(report["direction"][d]), flush=True)
    print("\n>>> Put into face_direction.py: UP_THR, DOWN_THR =", report["direction"]["yunet"]["pitch_thr (UP_THR, DOWN_THR)"])

    # 3) ANGLE-WISE results in 15-degree steps of |yaw| (true angle from AFLW2000 labels)
    #    - detection rate of each face detector
    #    - direction accuracy of our live keypoint method and of the YuNet-landmark method
    #    Direction is judged on the test half; the only thing set on the calibration half is the
    #    dataset's left/right sign convention (and, for landmarks, the threshold above).
    def yaw_class(yaw_deg):
        return "FRONT" if abs(yaw_deg) <= yaw_bin else ("LEFT" if yaw_deg < 0 else "RIGHT")
    cal = [r for r in rows if r["half"] == "calib"]
    flip = lambda lab, s: {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(lab, lab) if s < 0 else lab
    s_pose = max((1, -1), key=lambda s: np.mean([flip(r["pose_dir"], s) == yaw_class(r["yaw"]) for r in cal]))
    yd = report["direction"]["yunet"]
    sy_y = 1 if np.corrcoef([ratios(r["yunet"])[0] for r in cal if r["yunet"]],
                            [r["yaw"] for r in cal if r["yunet"]])[0, 1] > 0 else -1
    edges = list(range(0, 91, 15))
    report["by_yaw_angle"] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = [r for r in rows if lo <= abs(r["yaw"]) < hi or (hi == 90 and abs(r["yaw"]) >= 90)]
        bt = [r for r in b if r["half"] == "test"]
        ent = {"faces": len(b)}
        for d in ("mtcnn", "yunet", "haar"):
            ent[f"{d}_detection_rate"] = round(float(np.mean([r[d + "_found"] for r in b])), 3) if b else None
        ent["keypoint_direction_accuracy"] = round(float(np.mean(
            [flip(r["pose_dir"], s_pose) == yaw_class(r["yaw"]) for r in bt])), 3) if bt else None
        ent["keypoint_direction_unknown_rate"] = round(float(np.mean([r["pose_dir"] == "UNKNOWN" for r in bt])), 3) if bt else None
        lt = [r for r in bt if r["yunet"]]
        ent["landmark_direction_accuracy (YuNet, face found)"] = round(float(np.mean(
            [("LEFT" if sy_y * ratios(r["yunet"])[0] < -yd["yaw_thr"] else "RIGHT" if sy_y * ratios(r["yunet"])[0] > yd["yaw_thr"]
              else "FRONT") == yaw_class(r["yaw"]) for r in lt])), 3) if lt else None
        report["by_yaw_angle"][f"{lo}-{hi} deg"] = ent
        print(f"  yaw {lo:2d}-{hi:2d} deg:", json.dumps(ent), flush=True)

    # 4) evidence image: 2 faces per angle step with every detector's box (green MTCNN, blue YuNet, red Haar)
    tiles = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = [r for r in rows if lo <= abs(r["yaw"]) < hi]
        for r in random.Random(0).sample(b, min(2, len(b))):
            img = cv2.imread(r["file"])
            for d, col in (("mtcnn", (0, 200, 0)), ("yunet", (255, 120, 0)), ("haar", (0, 0, 255))):
                if r[d + "_box"]:
                    x, y, w, h = map(int, r[d + "_box"])
                    cv2.rectangle(img, (x, y), (x + w, y + h), col, 3)
            t = cv2.resize(img, (220, 220))
            cv2.rectangle(t, (0, 0), (220, 24), (0, 0, 0), -1)
            cv2.putText(t, f"yaw {r['yaw']:+.0f} deg | dir {flip(r['pose_dir'], s_pose)}", (4, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(t)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros((220, 220, 3), np.uint8))
        (ROOT / "eval" / "evidence").mkdir(exist_ok=True)
        cv2.imwrite(str(ROOT / "eval" / "evidence" / "aflw_angles_detectors.jpg"),
                    cv2.vconcat([cv2.hconcat(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
        print("Saved eval/evidence/aflw_angles_detectors.jpg (green MTCNN, blue YuNet, red Haar)")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["wider", "aflw", "all"])
    ap.add_argument("--n", type=int, default=500, help="WIDER val images (random, seed 0)")
    ap.add_argument("--min-h", type=int, default=40, help="WIDER: ignore faces smaller than this height")
    a = ap.parse_args()
    out = {}
    if a.which in ("wider", "all"):
        out["wider"] = wider(a.n, a.min_h)
    if a.which in ("aflw", "all"):
        out["aflw"] = aflw()
    p = ROOT / "eval" / f"results_faces_{a.which}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\nSaved {p}  <- send this file to update the metrics document")
