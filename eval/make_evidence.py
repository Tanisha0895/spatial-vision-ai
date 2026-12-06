"""
make_evidence.py - Saves labelled example images ("screenshots") as a record of what each model
actually outputs, for the report and the panel. Uses the PASCAL VOC 2007 test set.

Creates in eval/evidence/:
  face_direction_examples.jpg   per class FRONT/LEFT/RIGHT/BACK: 4 correct + 2 wrong people
                                (green = correct, red = wrong; label = truth -> prediction)
  face_detectors_compare.jpg    same photos, boxes from MTCNN (green), YuNet (blue), Haar (red)
  yolo_variants_compare.jpg     same photos run through YOLOv8 n / s / m / l
  live_pipeline_examples.jpg    full live output (grid, distance, facing, gender) on a few photos

  python eval/make_evidence.py --voc data/voc_test/VOCdevkit/VOC2007
"""
import argparse
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "eval" / "evidence"
VOC_POSE = {"Frontal": "FRONT", "Left": "LEFT", "Right": "RIGHT", "Rear": "BACK"}


def persons(voc):
    for img_id in (voc / "ImageSets/Main/test.txt").read_text().split():
        for o in ET.parse(voc / "Annotations" / f"{img_id}.xml").getroot().findall("object"):
            pose = o.find("pose").text
            if o.find("name").text == "person" and pose in VOC_POSE and o.find("difficult").text == "0":
                b = [int(float(o.find(f"bndbox/{k}").text)) for k in ("xmin", "ymin", "xmax", "ymax")]
                if b[3] - b[1] >= 150:
                    yield img_id, VOC_POSE[pose], b


def tile(img, text, color, size=(200, 260)):
    t = cv2.resize(img, size)
    cv2.rectangle(t, (0, size[1] - 24), (size[0], size[1]), (0, 0, 0), -1)
    cv2.putText(t, text, (4, size[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return t


def grid(tiles, cols):
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    return cv2.vconcat([cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def face_direction_examples(voc):
    from face_direction import FaceDirection
    fdir = FaceDirection("cpu", gender_model=None)
    people = list(persons(voc))
    random.Random(0).shuffle(people)
    picks = {c: {"ok": [], "bad": []} for c in VOC_POSE.values()}
    for img_id, gt, b in people:
        want = picks[gt]
        if len(want["ok"]) >= 4 and len(want["bad"]) >= 2:
            continue
        img = cv2.imread(str(voc / "JPEGImages" / f"{img_id}.jpg"))
        pred = fdir.analyze(img, [b])[0]["facing"]
        key = "ok" if pred == gt else "bad"
        if len(want[key]) < (4 if key == "ok" else 2):
            crop = img[b[1]:b[3], b[0]:b[2]].copy()
            want[key].append(tile(crop, f"true {gt} -> {pred}", (0, 255, 0) if key == "ok" else (0, 0, 255)))
        if all(len(v["ok"]) >= 4 and len(v["bad"]) >= 2 for v in picks.values()):
            break
    rows = [cv2.hconcat(picks[c]["ok"] + picks[c]["bad"]) for c in ("FRONT", "LEFT", "RIGHT", "BACK")]
    cv2.imwrite(str(OUT / "face_direction_examples.jpg"), cv2.vconcat(rows))


def detector_compare(voc, ids):
    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(keep_all=True, device="cpu")
    yunet = cv2.FaceDetectorYN.create(str(ROOT / "models/face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)
    haar = cv2.CascadeClassifier(str(ROOT / "models/haarcascade_frontalface_default.xml"))
    tiles = []
    for img_id in ids:
        img = cv2.imread(str(voc / "JPEGImages" / f"{img_id}.jpg"))
        counts = {}
        b, p = mtcnn.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        m = [] if b is None else [x for x, s in zip(b, p) if s >= 0.9]
        yunet.setInputSize((img.shape[1], img.shape[0]))
        _, y = yunet.detect(img)
        y = [] if y is None else y
        h = haar.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(20, 20))
        out = img.copy()
        for x1, y1, x2, y2 in m:
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 3)
        for r in y:
            x, yy, w, hh = map(int, r[:4])
            cv2.rectangle(out, (x + 2, yy + 2), (x + w - 2, yy + hh - 2), (255, 120, 0), 2)
        for x, yy, w, hh in (h if len(h) else []):
            cv2.rectangle(out, (x + 4, yy + 4), (x + w - 4, yy + hh - 4), (0, 0, 255), 2)
        counts = f"MTCNN {len(m)} | YuNet {len(y)} | Haar {len(h)}"
        tiles.append(tile(out, counts, (255, 255, 255), (320, 260)))
    cv2.imwrite(str(OUT / "face_detectors_compare.jpg"), grid(tiles, 3))


def yolo_compare(voc, ids):
    from ultralytics import YOLO
    from drawing import COLORS  # noqa: F401
    cols = []
    for name in ("yolov8n", "yolov8s", "yolov8m", "yolov8l"):
        y = YOLO(str(ROOT / f"{name}.pt") if (ROOT / f"{name}.pt").exists() else f"{name}.pt")
        col = []
        for img_id in ids:
            img = cv2.imread(str(voc / "JPEGImages" / f"{img_id}.jpg"))
            r = y(img, conf=0.45, verbose=False)[0]
            out = r.plot(line_width=2, font_size=10)
            col.append(tile(out, f"{name}: {len(r.boxes)} objects", (255, 255, 255), (300, 240)))
        cols.append(cv2.vconcat(col))
    cv2.imwrite(str(OUT / "yolo_variants_compare.jpg"), cv2.hconcat(cols))


def live_examples(voc, ids):
    from drawing import draw
    from spatial_core import SpatialAI
    ai = SpatialAI(face_dir=True, depth_model="midas")
    tiles = []
    for img_id in ids:
        img = cv2.imread(str(voc / "JPEGImages" / f"{img_id}.jpg"))
        dets, _ = ai.analyze(img)
        tiles.append(cv2.resize(draw(img, dets), (480, 360)))
    cv2.imwrite(str(OUT / "live_pipeline_examples.jpg"), grid(tiles, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc", required=True, type=Path)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # photos with several people at different distances (fixed, so the record is reproducible)
    people_imgs = sorted({i for i, _, _ in persons(a.voc)})
    ids = random.Random(3).sample(people_imgs, 6)
    face_direction_examples(a.voc); print("saved face_direction_examples.jpg", flush=True)
    detector_compare(a.voc, ids); print("saved face_detectors_compare.jpg", flush=True)
    yolo_compare(a.voc, ids[:4]); print("saved yolo_variants_compare.jpg", flush=True)
    live_examples(a.voc, ids[:4]); print("saved live_pipeline_examples.jpg", flush=True)
    print(f"All evidence images are in {OUT}")
