"""
eval_yolo_voc.py - Evaluates YOLOv8 n/s/m/l on the PASCAL VOC 2007 TEST set.

Why VOC 2007 test?
  * Public, standard benchmark (4,952 photos, 20 object classes, human-labelled boxes)
  * YOLOv8 was trained on COCO, NEVER on VOC -> unseen data -> fair test
  * all 20 VOC classes also exist in COCO, so no retraining is needed

What is measured (per model):
  1. mAP@0.5 and mAP@0.5:0.95   (standard detection metric, over all thresholds)
  2. Precision, Recall, F1       (at our system's operating point conf=0.45, IoU>=0.5)
  3. Accuracy (TP / (TP+FP+FN))  (standard "accuracy" proxy for detection; there are no TNs)
  4. 3x3 grid accuracy           (of correctly detected objects, how many land in the CORRECT cell)
     + 3-sector (LEFT/AHEAD/RIGHT) accuracy - what the voice alert says
  5. Speed (ms/image on CPU)

Usage (run from the project folder; the dataset downloads automatically the first time, ~440 MB):
  python eval/eval_yolo_voc.py                  official run: 1,000 images, YOLOv8 n/s/m/l (~30-40 min on CPU)
  python eval/eval_yolo_voc.py --n 100          quick live demo (~5 min on CPU)
  python eval/eval_yolo_voc.py --models v9      YOLOv9 t/s/m/c      (shortcuts: v8, v9, v10, tiny, all)
  python eval/eval_yolo_voc.py --models v8 v9 v10 --n 100          all 12 models in one table
  python eval/eval_yolo_voc.py --models yolov8n.pt yolov10n.pt     any individual models
"""
import argparse
import json
import random
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# VOC class -> COCO class name (YOLOv8's names)
VOC2COCO = {
    "aeroplane": "airplane", "bicycle": "bicycle", "bird": "bird", "boat": "boat",
    "bottle": "bottle", "bus": "bus", "car": "car", "cat": "cat", "chair": "chair",
    "cow": "cow", "diningtable": "dining table", "dog": "dog", "horse": "horse",
    "motorbike": "motorcycle", "person": "person", "pottedplant": "potted plant",
    "sheep": "sheep", "sofa": "couch", "train": "train", "tvmonitor": "tv",
}
CLASSES = list(VOC2COCO.values())
SYSTEM_CONF = 0.45  # spatial_core.MIN_CONF


def load_gt(voc, img_id):
    root = ET.parse(voc / "Annotations" / f"{img_id}.xml").getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    objs = []
    for o in root.findall("object"):
        b = o.find("bndbox")
        objs.append({
            "cls": VOC2COCO[o.find("name").text],
            "box": [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")],
            "difficult": o.find("difficult") is not None and o.find("difficult").text == "1",
        })
    return w, h, objs


def iou(a, b):
    """a: (4,), b: (N,4) -> (N,)"""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda t: (t[..., 2] - t[..., 0]) * (t[..., 3] - t[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def cell(box, w, h):
    """3x3 grid cell: (row, col). col 0/1/2 = LEFT/AHEAD/RIGHT."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return min(int(3 * cy / h), 2), min(int(3 * cx / w), 2)


def match(preds, gts, thr):
    """Greedy matching, highest score first (standard VOC/COCO protocol).
    Returns list of (score, status, gt_index); status: 1=TP, 0=FP, -1=ignore(difficult)."""
    out, used = [], set()
    gboxes = np.array([g["box"] for g in gts]) if gts else np.zeros((0, 4))
    for p in sorted(preds, key=lambda p: -p["score"]):
        if len(gboxes) == 0:
            out.append((p["score"], 0, None)); continue
        ious = iou(np.array(p["box"]), gboxes)
        ious[[i for i in range(len(gts)) if i in used]] = 0  # already taken
        j = int(ious.argmax())
        if ious[j] >= thr:
            if gts[j]["difficult"]:
                out.append((p["score"], -1, j))
            else:
                used.add(j); out.append((p["score"], 1, j))
        else:
            out.append((p["score"], 0, None))
    return out


def average_precision(scores, tps, n_gt):
    """101-point interpolated AP (COCO style)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.array(scores))
    tp = np.array(tps)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]  # precision envelope
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(rec, r, side="left")
        ap += prec[idx] if idx < len(prec) else 0
    return ap / 101


def evaluate(model_path, voc, ids, imgsz):
    model = YOLO(model_path)
    name2id = {v: k for k, v in model.names.items()}
    keep = [name2id[c] for c in CLASSES]
    preds_all, gts_all, times = [], [], []

    model.predict(str(voc / "JPEGImages" / f"{ids[0]}.jpg"), verbose=False, imgsz=imgsz)  # warm-up
    for i, img_id in enumerate(ids):
        w, h, gts = load_gt(voc, img_id)
        t0 = time.perf_counter()
        r = model.predict(str(voc / "JPEGImages" / f"{img_id}.jpg"), conf=0.001, iou=0.7,
                          classes=keep, max_det=300, imgsz=imgsz, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        preds = [{"cls": model.names[int(c)], "box": b.tolist(), "score": float(s)}
                 for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                    r.boxes.conf.cpu().numpy())]
        preds_all.append(preds); gts_all.append((w, h, gts))
        if (i + 1) % max(1, len(ids) // 10) == 0:
            print(f"  {model_path}: {i + 1}/{len(ids)} images", flush=True)

    # ---- mAP over IoU 0.50:0.95 ----
    aps = {t: [] for t in np.arange(0.5, 0.96, 0.05).round(2)}
    per_class_ap50 = {}
    for c in CLASSES:
        n_gt = sum(1 for _, _, g in gts_all for o in g if o["cls"] == c and not o["difficult"])
        for t in aps:
            scores, tps = [], []
            for preds, (_, _, gts) in zip(preds_all, gts_all):
                for s, st, _ in match([p for p in preds if p["cls"] == c],
                                      [o for o in gts if o["cls"] == c], t):
                    if st >= 0:
                        scores.append(s); tps.append(st)
            ap = average_precision(scores, tps, n_gt)
            if not np.isnan(ap):
                aps[t].append(ap)
                if t == 0.5:
                    per_class_ap50[c] = round(ap, 4)

    # ---- system operating point: conf >= 0.45, IoU >= 0.5 ----
    TP = FP = FN = 0
    grid_ok = sector_ok = 0
    person = {"TP": 0, "FP": 0, "FN": 0}
    for preds, (w, h, gts) in zip(preds_all, gts_all):
        for c in CLASSES:
            cg = [o for o in gts if o["cls"] == c]
            res = match([p for p in preds if p["cls"] == c and p["score"] >= SYSTEM_CONF], cg, 0.5)
            cp = sorted([p for p in preds if p["cls"] == c and p["score"] >= SYSTEM_CONF],
                        key=lambda p: -p["score"])
            tp = sum(1 for _, st, _ in res if st == 1)
            fp = sum(1 for _, st, _ in res if st == 0)
            fn = sum(1 for o in cg if not o["difficult"]) - tp
            TP += tp; FP += fp; FN += fn
            if c == "person":
                person["TP"] += tp; person["FP"] += fp; person["FN"] += fn
            for p, (_, st, j) in zip(cp, res):
                if st == 1:
                    pc, gc = cell(p["box"], w, h), cell(cg[j]["box"], w, h)
                    grid_ok += pc == gc
                    sector_ok += pc[1] == gc[1]

    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
    pP = person["TP"] / max(person["TP"] + person["FP"], 1)
    pR = person["TP"] / max(person["TP"] + person["FN"], 1)
    return {
        "model": Path(model_path).stem,
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 1),
        "images": len(ids),
        "mAP50": round(float(np.mean(aps[0.5])), 4),
        "mAP50_95": round(float(np.mean([np.mean(v) for v in aps.values()])), 4),
        "precision": round(P, 4), "recall": round(R, 4),
        "f1": round(2 * P * R / max(P + R, 1e-9), 4),
        "accuracy_tp_over_all": round(TP / max(TP + FP + FN, 1), 4),
        "TP": TP, "FP": FP, "FN": FN,
        "person_precision": round(pP, 4), "person_recall": round(pR, 4),
        "person_f1": round(2 * pP * pR / max(pP + pR, 1e-9), 4),
        "grid3x3_accuracy": round(grid_ok / max(TP, 1), 4),
        "sector3_accuracy": round(sector_ok / max(TP, 1), 4),
        "ms_per_image_cpu": round(1000 * float(np.median(times)), 1),
        "fps_cpu": round(1 / float(np.median(times)), 1),
        "per_class_ap50": per_class_ap50,
    }


# Model families, matched by size: v8n ~ v9t ~ v10n (tiny) ... v8l ~ v9c ~ v10l (large)
PRESETS = {
    "v8": ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"],    # Ultralytics, Jan 2023
    "v9": ["yolov9t.pt", "yolov9s.pt", "yolov9m.pt", "yolov9c.pt"],    # Wang et al., Feb 2024 (PGI + GELAN)
    "v10": ["yolov10n.pt", "yolov10s.pt", "yolov10m.pt", "yolov10l.pt"],  # Tsinghua, May 2024 (NMS-free)
}
PRESETS["all"] = PRESETS["v8"] + PRESETS["v9"] + PRESETS["v10"]
PRESETS["tiny"] = ["yolov8n.pt", "yolov9t.pt", "yolov10n.pt"]  # the size our live system uses


def expand_models(names):
    out = []
    for n in names:
        out += PRESETS.get(n.lower(), [n])
    return out


ROOT = Path(__file__).resolve().parent.parent
VOC_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip"
DEFAULT_VOC = ROOT / "data" / "voc_test" / "VOCdevkit" / "VOC2007"


def ensure_voc(voc):
    """Download + extract VOC 2007 test the first time (only for the default location)."""
    if (voc / "ImageSets/Main/test.txt").exists():
        return voc
    if voc != DEFAULT_VOC:
        raise SystemExit(f"VOC 2007 not found at {voc}")
    z = ROOT / "data" / "VOCtest_06-Nov-2007.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    if not z.exists():
        print(f"[data] Downloading PASCAL VOC 2007 test set (~440 MB, once)...", flush=True)
        def progress(blocks, size, total):
            done = min(blocks * size, total)
            print(f"\r[data] {done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
        try:
            urllib.request.urlretrieve(VOC_URL, z.with_suffix(".part"), progress)
        except Exception as e:
            raise SystemExit(f"\nDownload failed ({e}). Download {VOC_URL} in a browser and save it as {z}")
        z.with_suffix(".part").rename(z)
        print()
    print("[data] Extracting...", flush=True)
    with zipfile.ZipFile(z) as f:
        f.extractall(ROOT / "data" / "voc_test")
    return voc


def print_table(results):
    """The comparison table to show the panel."""
    cols = [("Model", "model", "{}"), ("Params(M)", "params_M", "{:.1f}"), ("mAP@0.5", "mAP50", "{:.3f}"),
            ("mAP@.5:.95", "mAP50_95", "{:.3f}"), ("Precision", "precision", "{:.3f}"), ("Recall", "recall", "{:.3f}"),
            ("F1", "f1", "{:.3f}"), ("Accuracy", "accuracy_tp_over_all", "{:.1%}"),
            ("Person F1", "person_f1", "{:.3f}"), ("ms/img", "ms_per_image_cpu", "{:.0f}"), ("FPS", "fps_cpu", "{:.1f}")]
    rows = [[f.format(r[k]) for _, k, f in cols] for r in results]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, (h, _, _) in enumerate(cols)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = lambda cells: "| " + " | ".join(c.rjust(w) for c, w in zip(cells, widths)) + " |"
    print("\n" + line + "\n" + fmt([h for h, _, _ in cols]) + "\n" + line)
    for row in rows:
        print(fmt(row))
    print(line)
    n = results[0]["images"]
    print(f"PASCAL VOC 2007 test, {n} random images (seed 0). Precision/Recall/F1/Accuracy at confidence >= {SYSTEM_CONF},"
          f" IoU >= 0.5.\nAccuracy = TP / (TP + FP + FN). Speed = this computer.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", type=Path, default=DEFAULT_VOC, help="VOC2007 folder (default: auto-download)")
    ap.add_argument("--n", type=int, default=1000, help="random subset size (0 = all 4952)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--models", nargs="+", default=["v8"], help="model files or shortcuts: v8 v9 v10 all")
    ap.add_argument("--out", help="default: eval/results_yolo_voc.json (official 1,000-image run) "
                                  "or eval/results_yolo_voc_n<N>.json for other sizes")
    a = ap.parse_args()
    # file name says which models + how many images, so runs never overwrite each other
    tag = "-".join(m.lower() for m in a.models) if all(m.lower() in PRESETS for m in a.models) else "custom"
    if a.out:
        out = Path(a.out)
    elif tag == "v8" and a.n == 1000:
        out = ROOT / "eval" / "results_yolo_voc.json"  # the official YOLOv8 run (metrics document)
    else:
        out = ROOT / "eval" / f"results_yolo_voc_{tag}_n{a.n}.json"

    voc = ensure_voc(a.voc)
    ids = (voc / "ImageSets/Main/test.txt").read_text().split()
    if a.n:
        ids = sorted(random.Random(a.seed).sample(ids, a.n))
    results = []
    for m in expand_models(a.models):
        print(f"[eval] {m} on {len(ids)} images", flush=True)
        r = evaluate(m, voc, ids, a.imgsz)
        print(json.dumps({k: v for k, v in r.items() if k != "per_class_ap50"}))
        results.append(r)
        out.write_text(json.dumps(results, indent=2))
    print_table(results)
    print(f"Saved {out}")
