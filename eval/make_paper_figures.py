"""
make_paper_figures.py - Generates every figure of the PBL paper from the measured
results JSONs (nothing hand-drawn into the data). Output: eval/figures/*.png

  python eval/make_paper_figures.py            all figures whose inputs exist
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "eval" / "figures"
FIG.mkdir(exist_ok=True)

# validated categorical palette (fixed order, labels carry identity)
C = {"v8": "#2a78d6", "v9": "#eb6834", "v10": "#1baf7a",
     "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
     "yellow": "#eda100", "magenta": "#e87ba4", "green": "#008300"}
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(name):
    p = ROOT / "eval" / name
    return json.loads(p.read_text()) if p.exists() else None


def fam(model):
    return "v10" if model.startswith("yolov10") else "v9" if model.startswith("yolov9") else "v8"


def yolo_rows():
    rows = (load("results_yolo_voc.json") or []) + (load("results_yolo_voc_v9-v10_n1000.json") or [])
    return [r for r in rows if r.get("images") == 1000]


# ------------------------------------------------- Figure: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fc", ec="#2a78d6"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.4,
                                   joinstyle="round"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1.3))

    box(0.0, 1.3, 1.5, 0.9, "RGB webcam\n640×480")
    box(2.1, 2.3, 2.3, 0.9, "YOLOv8n\nobject detection")
    box(2.1, 0.3, 2.3, 0.9, "MiDaS Small\nmonocular depth")
    box(5.0, 1.3, 2.4, 0.9, "Spatial fusion\nROI median depth · 3×3 grid\nVERY CLOSE / MID / FAR", fc="#fdeee7", ec="#eb6834")
    box(5.0, 2.9, 2.4, 0.8, "YOLOv8n-pose + YuNet\nfacing + head + gender", fc="#e8f6f0", ec="#1baf7a")
    box(8.0, 2.0, 1.9, 0.9, "Voice alerts\ngTTS + pygame")
    box(8.0, 0.6, 1.9, 0.9, "FastAPI backend\n+ dashboard")
    arrow(1.5, 1.75, 2.1, 2.6); arrow(1.5, 1.75, 2.1, 0.85)
    arrow(4.4, 2.6, 5.0, 1.95); arrow(4.4, 0.85, 5.0, 1.55)
    arrow(4.4, 2.75, 5.0, 3.2)
    arrow(7.4, 3.0, 8.0, 2.6); arrow(7.4, 1.6, 8.0, 2.2); arrow(7.4, 1.5, 8.0, 1.05)
    ax.set_xlim(-0.1, 10.0); ax.set_ylim(0, 3.9)
    fig.savefig(FIG / "fig1_architecture.png"); plt.close(fig)


# ------------------------------------------------- Figure: F1 vs FPS (12 models)
def fig_f1_fps():
    rows = yolo_rows()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    offs = {"yolov8l": (7, 2), "yolov9c": (-24, 8), "yolov9m": (6, 9), "yolov8m": (6, -13),
            "yolov10l": (7, 4), "yolov10m": (7, 4), "yolov8s": (7, -4), "yolov9s": (-28, -5),
            "yolov10s": (7, 4), "yolov8n": (7, -4), "yolov9t": (-30, -6), "yolov10n": (-8, 9)}
    for r in rows:
        f = fam(r["model"])
        ax.scatter(r["fps_cpu"], r["f1"], s=70, color=C[f], zorder=3)
        ax.annotate(r["model"].replace("yolo", ""), (r["fps_cpu"], r["f1"]),
                    xytext=offs[r["model"]], textcoords="offset points", fontsize=8.5, color=INK)
    for f, lab in [("v8", "YOLOv8 (2023)"), ("v9", "YOLOv9 (2024)"), ("v10", "YOLOv10 (2024)")]:
        ax.scatter([], [], color=C[f], label=lab, s=70)
    ax.set_xlabel("Speed on 2-core CPU (frames per second, log scale)")
    ax.set_ylabel("F1 score at conf ≥ 0.45")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 15]); ax.set_xticklabels([1, 2, 5, 10, 15])
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIG / "fig2_f1_vs_fps.png"); plt.close(fig)


# ------------------------------------------------- Figure: mAP grouped bars
def fig_map_bars():
    rows = {r["model"]: r for r in yolo_rows()}
    sizes = [("Tiny", ["yolov8n", "yolov9t", "yolov10n"]), ("Small", ["yolov8s", "yolov9s", "yolov10s"]),
             ("Medium", ["yolov8m", "yolov9m", "yolov10m"]), ("Large", ["yolov8l", "yolov9c", "yolov10l"])]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    w = 0.26
    for j, f in enumerate(["v8", "v9", "v10"]):
        xs = np.arange(4) + (j - 1) * (w + 0.015)
        ys = [rows[m[1][j]]["mAP50"] for m in sizes]
        ax.bar(xs, ys, width=w, color=C[f], label=f"YOLO{f}", edgecolor="white", lw=1)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.004, f"{y:.3f}", ha="center", fontsize=7.6, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([s[0] for s in sizes])
    ax.set_ylabel("mAP@0.5 (VOC 2007 test, 1,000 images)")
    ax.set_ylim(0.78, 0.925); ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False, ncols=3, loc="upper left")
    fig.savefig(FIG / "fig3_map_by_size.png"); plt.close(fig)


# ------------------------------------------------- Figure: detector found-rate by orientation
def fig_detector_orientation():
    r = load("results_face_direction_test.json")
    if not r:
        return
    rate = r["face_found_rate"]
    orients = ["FRONT", "LEFT", "RIGHT", "BACK"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.26
    for j, (det, col) in enumerate([("yunet", "blue"), ("mtcnn", "orange"), ("haar", "magenta")]):
        xs = np.arange(4) + (j - 1) * (w + 0.015)
        ys = [100 * rate[det][o] for o in orients]
        ax.bar(xs, ys, width=w, color=C[col], label={"yunet": "YuNet", "mtcnn": "MTCNN", "haar": "Haar"}[det],
               edgecolor="white", lw=1)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Front", "Left side", "Right side", "Back of head\n(lower is better)"])
    ax.set_ylabel("Faces found (%)")
    ax.set_ylim(0, 103); ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(frameon=False)
    fig.savefig(FIG / "fig8_detector_orientation.png"); plt.close(fig)


# ------------------------------------------------- Figures from the baseline study
def figs_baselines():
    r = load("results_facing_baselines.json")
    if not r:
        print("results_facing_baselines.json not ready, skipping those figures")
        return
    short = {"Proposed (rule-based)": "Proposed", "Logistic Regression": "LogReg", "SVM (RBF)": "SVM",
             "Random Forest": "RF", "XGBoost": "XGB", "MLP": "MLP"}
    colors = {"Proposed": C["orange"], "LogReg": "#9ec5f4", "SVM": "#6da7ec",
              "RF": "#3987e5", "XGB": "#256abf", "MLP": "#104281"}

    # confusion matrices: proposed vs best baseline
    cm = r["confusion"]; labels = cm["labels"]; best = r["best_baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, name in zip(axes, ["Proposed (rule-based)", best]):
        M = np.array(cm[name], float)
        Mn = M / M.sum(1, keepdims=True)
        ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if Mn[i, j] > 0.55 else INK)
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_title(short.get(name, name), fontsize=10)
    axes[0].set_ylabel("True")
    fig.savefig(FIG / "fig5_confusion.png"); plt.close(fig)

    # robustness: noise + dropout
    rob = r["robustness"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for name in rob["methods"]:
        s = short[name]
        kw = dict(color=colors[s], lw=2.2 if s == "Proposed" else 1.4,
                  marker="o", ms=5 if s == "Proposed" else 3.5)
        axes[0].plot(rob["noise_px"], rob["methods"][name]["noise_f1"], label=s, **kw)
        axes[1].plot([int(100 * d) for d in rob["drop_frac"]], rob["methods"][name]["drop_f1"], **kw)
    axes[0].set_xlabel("Gaussian keypoint noise σ (pixels)")
    axes[1].set_xlabel("Keypoints dropped (%)")
    axes[0].set_ylabel("Macro-F1 (test)")
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, ncols=2)
    fig.savefig(FIG / "fig6_robustness.png"); plt.close(fig)

    # data efficiency
    red = r["reduced_training"]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    xs = [int(100 * f) for f in red["fractions"]]
    for name, ys in red["methods"].items():
        s = short[name]
        ax.plot(xs, ys, color=colors[s], marker="o", ms=4, lw=1.4, label=s)
    ax.axhline(red["proposed_const"], color=colors["Proposed"], lw=2.2, ls="--")
    ax.text(xs[0], red["proposed_const"] + 0.012, "Proposed (no training needed)",
            fontsize=8.5, color=colors["Proposed"])
    ax.set_xlabel("Share of training data used (%)")
    ax.set_ylabel("Accuracy (test)")
    ax.grid(alpha=0.25, lw=0.6); ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "fig7_data_efficiency.png"); plt.close(fig)

    # permutation importance
    imp = r["permutation_importance_top12"]
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    names = [i["feature"] for i in imp][::-1]
    vals = [i["mean"] for i in imp][::-1]
    errs = [i["std"] for i in imp][::-1]
    ax.barh(names, vals, xerr=errs, color=C["blue"], height=0.62, error_kw=dict(ecolor=INK2, lw=1))
    ax.set_xlabel(f"Permutation importance ({short.get(r['best_baseline'], r['best_baseline'])}, accuracy drop)")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    fig.savefig(FIG / "fig9_importance.png"); plt.close(fig)

    # MLP training curve: two measures -> two stacked panels, one shared x-axis (no dual axis)
    if r.get("mlp_curve"):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.4, 4.2), sharex=True,
                                     gridspec_kw={"hspace": 0.12})
        a1.plot(r["mlp_curve"]["loss"], color=C["blue"], lw=1.8)
        a1.set_ylabel("Training loss")
        a2.plot(r["mlp_curve"]["val_acc"], color=C["orange"], lw=1.8)
        a2.set_ylabel("Validation accuracy")
        a2.set_xlabel("Epoch")
        for ax in (a1, a2):
            ax.grid(alpha=0.25, lw=0.6)
        fig.savefig(FIG / "fig10_mlp_curve.png"); plt.close(fig)


if __name__ == "__main__":
    fig_architecture(); fig_f1_fps(); fig_map_bars(); fig_detector_orientation()
    figs_baselines()
    print("figures in", FIG)
    for f in sorted(FIG.glob("*.png")):
        print(" ", f.name)
