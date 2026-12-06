"""
eval_distance.py - How accurate are the distances? Tape measure vs the system, for the report.

Compares, on the SAME pictures:
    Depth Anything V2 Metric (new)  -> metres
    MiDaS Small (old)              -> relative value (not metres; shown to explain why it was replaced)

Two ways to collect the pictures:

  A) Webcam, guided (laptop):
        python eval/eval_distance.py --webcam
     Put a flat thing (door, wall, cupboard, big box) - or stand a person - straight in front of the
     camera. Measure the distance with a tape from the camera lens. Type the distance, press SPACE.
     Do e.g. 0.5, 1, 1.5, 2, 2.5, 3 m. Press q when done.

  B) Photos from any phone:
        python eval/eval_distance.py --photos my_photos
     Take photos with the object in the CENTRE of the picture. Put the distance in the file name:
     door_1.5m.jpg, wall_0.5m.jpg, person_2m.jpg ...

Output (eval/distance/):  results_distance.csv, results_distance.json, fig_distance.png
--save-scale  also writes depth_scale.json (a correction factor for THIS camera; used automatically).
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "eval" / "distance"
ROI = 0.12   # centre patch = 12 % of the picture's width/height


def centre(arr, frac=ROI):
    h, w = arr.shape[:2]
    dy, dx = max(2, int(h * frac / 2)), max(2, int(w * frac / 2))
    return arr[h // 2 - dy: h // 2 + dy, w // 2 - dx: w // 2 + dx]


class Models:
    def __init__(self):
        import torch
        from depth_metric import MetricDepth
        print("Loading Depth Anything V2 Metric ...", flush=True)
        self.metric = MetricDepth("cpu")
        self.metric.scale = 1.0          # measure the raw model, not a previous correction
        print("Loading MiDaS Small ...", flush=True)
        hub = "intel-isl/MiDaS:master"
        self.midas = torch.hub.load(hub, "MiDaS_small", trust_repo=True, skip_validation=True).eval()
        self.tf = torch.hub.load(hub, "transforms", trust_repo=True, skip_validation=True).small_transform
        self.torch = torch

    def measure(self, frame):
        t0 = time.perf_counter()
        m = float(np.median(centre(self.metric(frame))))
        t1 = time.perf_counter()
        with self.torch.no_grad():
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pred = self.midas(self.tf(rgb))
            pred = self.torch.nn.functional.interpolate(pred.unsqueeze(1), size=rgb.shape[:2],
                                                        mode="bicubic", align_corners=False).squeeze().numpy()
        r = float(np.median(centre(pred)))
        t2 = time.perf_counter()
        return m, r, 1000 * (t1 - t0), 1000 * (t2 - t1)


def from_photos(folder, models):
    rows = []
    for f in sorted(Path(folder).iterdir()):
        mt = re.search(r"(\d+(?:[.,]\d+)?)\s*m(?![a-z])", f.stem.lower())
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png") or not mt:
            continue
        img = cv2.imread(str(f))
        if img is None:
            continue
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)))
        true = float(mt.group(1).replace(",", "."))
        m, r, tm, tr = models.measure(img)
        rows.append({"source": f.name, "true_m": true, "metric_m": m, "midas_raw": r, "metric_ms": tm, "midas_ms": tr})
        print(f"{f.name:<30} tape {true:4.2f} m | Depth Anything {m:5.2f} m | MiDaS {r:7.1f}", flush=True)
    return rows


def from_webcam(cam, models):
    cap = cv2.VideoCapture(int(cam) if str(cam).isdigit() else cam)
    rows, typed = [], ""
    print("Type the tape distance (e.g. 1.5), press SPACE to record 5 frames, q to finish.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (640, 480))
        m, r, _, _ = models.measure(frame)
        show = frame.copy()
        h, w = show.shape[:2]
        dy, dx = int(h * ROI / 2), int(w * ROI / 2)
        cv2.rectangle(show, (w // 2 - dx, h // 2 - dy), (w // 2 + dx, h // 2 + dy), (0, 255, 255), 2)
        cv2.putText(show, f"Depth Anything: {m:.2f} m   MiDaS: {r:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(show, f"tape distance: {typed or '?'} m  (type it, SPACE = record, q = done)  saved: {len(rows)}",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("eval_distance", show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if chr(k) in "0123456789." and k != 255:
            typed += chr(k)
        elif k == 8:
            typed = typed[:-1]
        elif k == ord(" ") and typed:
            true = float(typed)
            OUT.mkdir(parents=True, exist_ok=True)
            for i in range(5):
                ok, fr = cap.read()
                fr = cv2.resize(fr, (640, 480))
                cv2.imwrite(str(OUT / f"webcam_{true}m_{i}.jpg"), fr)
                m, r, tm, tr = models.measure(fr)
                rows.append({"source": f"webcam_{true}m_{i}", "true_m": true, "metric_m": m, "midas_raw": r,
                             "metric_ms": tm, "midas_ms": tr})
            print(f"recorded tape {true} m -> Depth Anything {np.mean([x['metric_m'] for x in rows[-5:]]):.2f} m")
            typed = ""
    cap.release()
    cv2.destroyAllWindows()
    return rows


def report(rows, save_scale):
    OUT.mkdir(parents=True, exist_ok=True)
    t = np.array([r["true_m"] for r in rows])
    e = np.array([r["metric_m"] for r in rows])
    raw = np.array([r["midas_raw"] for r in rows])
    scale = float(np.sum(t * e) / np.sum(e * e))          # best single correction factor
    ec = e * scale
    res = {
        "n": len(rows),
        "metric_mae_m": round(float(np.mean(np.abs(e - t))), 3),
        "metric_mean_abs_pct_error": round(float(np.mean(np.abs(e - t) / t) * 100), 1),
        "metric_within_20pct": round(float(np.mean(np.abs(e - t) / t <= 0.2) * 100), 1),
        "calibration_scale": round(scale, 3),
        "calibrated_mae_m": round(float(np.mean(np.abs(ec - t))), 3),
        "calibrated_mean_abs_pct_error": round(float(np.mean(np.abs(ec - t) / t) * 100), 1),
        "spearman_metric": None, "spearman_midas": None,
        "metric_ms_median": round(float(np.median([r["metric_ms"] for r in rows])), 1),
        "midas_ms_median": round(float(np.median([r["midas_ms"] for r in rows])), 1),
    }
    try:
        from scipy.stats import spearmanr
        res["spearman_metric"] = round(float(spearmanr(t, -e)[0]), 3)    # closer -> smaller metres
        res["spearman_midas"] = round(float(spearmanr(t, raw)[0]), 3)    # closer -> bigger MiDaS value
    except Exception:
        pass
    with open(OUT / "results_distance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "results_distance.json").write_text(json.dumps(res, indent=1))

    # per-distance table
    print("\n tape (m) | Depth Anything (m) | error | MiDaS raw value")
    for d in sorted(set(t)):
        k = t == d
        print(f"   {d:5.2f}  |   {e[k].mean():6.2f}           | {100 * (e[k].mean() - d) / d:+5.0f} % | {raw[k].mean():8.1f}")
    print("\n" + json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    lim = [0, max(t.max(), e.max()) * 1.1]
    ax[0].plot(lim, lim, color="#999999", lw=1, ls="--", label="perfect")
    ax[0].scatter(t, e, s=36, color="#1f6feb", label="Depth Anything V2 Metric")
    ax[0].set(xlabel="True distance, tape measure (m)", ylabel="Estimated distance (m)",
              title=f"Metric depth: mean error {res['metric_mean_abs_pct_error']} %", xlim=lim, ylim=lim)
    ax[0].legend(frameon=False)
    ax[1].scatter(t, raw, s=36, color="#d1242f")
    ax[1].set(xlabel="True distance, tape measure (m)", ylabel="MiDaS raw value (no unit)",
              title="MiDaS (old): relative value, not metres")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_distance.png", dpi=200)
    print(f"\nSaved {OUT / 'fig_distance.png'}, results_distance.csv, results_distance.json")
    if save_scale:
        (ROOT / "depth_scale.json").write_text(json.dumps({"scale": round(scale, 4), "from_n_measurements": len(rows)}))
        print(f"Saved depth_scale.json (scale {scale:.3f}) - the app now uses it automatically.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--webcam", action="store_true")
    g.add_argument("--photos", type=Path)
    ap.add_argument("--camera", default="0")
    ap.add_argument("--save-scale", action="store_true")
    a = ap.parse_args()
    models = Models()
    rows = from_webcam(a.camera, models) if a.webcam else from_photos(a.photos, models)
    if len(rows) < 3:
        raise SystemExit("Need at least 3 measurements.")
    report(rows, a.save_scale)
