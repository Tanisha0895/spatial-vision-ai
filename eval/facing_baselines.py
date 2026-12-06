"""
facing_baselines.py - Five standard ML algorithms vs the proposed rule-based method
on person facing-direction classification (FRONT / LEFT / RIGHT / BACK).

This is the fair-comparison study the PBL paper format requires:
  * identical data partitions   : VOC 2007 trainval (train) and VOC 2007 test (test),
                                  the same splits used everywhere else in the project
  * identical input information : the same 17 YOLOv8n-pose keypoints (x, y, confidence)
                                  that the proposed rule-based method reads
  * five standard algorithms    : Logistic Regression, SVM (RBF), Random Forest,
                                  XGBoost, Multilayer Perceptron (tabular set, because
                                  the input is a 51-value tabular feature vector)
  * 5 random seeds for stochastic models -> mean +/- std + 95% CI
  * statistical test            : McNemar's exact test, proposed vs best baseline
  * cost reporting              : training time, inference time, model size
  * ablation                    : each rule of the proposed method removed one at a time
  * robustness                  : keypoint noise, keypoint dropout, reduced training data
  * explainability              : permutation importance on the best baseline

Protocol: every labelled person is evaluated. When the pose model found no keypoints
for a person (no match), every method falls back to predicting FRONT (the majority
class) so all methods face the same cases. Features are normalised per person
(centre and scale of the visible keypoint cloud), so position in the image does not leak.

Run (container/laptop; needs eval/cache_facedir_*.pkl from eval_face_direction.py):
  python eval/facing_baselines.py
"""
import json
import pickle
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
import face_direction as fd  # noqa: E402

LABELS = ["FRONT", "LEFT", "RIGHT", "BACK"]
L2I = {l: i for i, l in enumerate(LABELS)}
SEEDS = [0, 1, 2, 3, 4]
KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
            "l_wri", "r_wri", "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]
FEAT_NAMES = [f"{k}_{a}" for k in KP_NAMES for a in ("x", "y")] + [f"{k}_c" for k in KP_NAMES]


# ------------------------------------------------------------------ data
def load_split(name):
    rows = pickle.loads((ROOT / "eval" / f"cache_facedir_{name}.pkl").read_bytes())
    return rows


def features(kxy, kcf):
    """(17,2) coords + (17,) conf -> 51 normalised features."""
    v = kcf > 0.2
    pts = kxy[v] if v.any() else kxy
    c = pts.mean(0)
    s = max(pts.max(0).max() - pts.min(0).min(), 1e-6) if len(pts) > 1 else 1.0
    xy = (kxy - c) / s
    return np.concatenate([xy.reshape(-1), kcf])


def build_xy(rows, noise_px=0.0, drop_frac=0.0, rng=None):
    """Rows -> X (n,51), y (n,), has_kp mask. Optional perturbations (applied to inputs)."""
    X, y, has = [], [], []
    for r in rows:
        y.append(L2I[r["gt"]])
        if r["kxy"] is None:
            X.append(np.zeros(51)); has.append(False); continue
        kxy, kcf = r["kxy"].astype(float).copy(), r["kcf"].astype(float).copy()
        if rng is not None:
            if noise_px:
                kxy += rng.normal(0, noise_px, kxy.shape)
            if drop_frac:
                kcf[rng.random(17) < drop_frac] = 0.0
        X.append(features(kxy, kcf)); has.append(True)
    return np.array(X), np.array(y), np.array(has)


def rule_predict(rows, noise_px=0.0, drop_frac=0.0, rng=None, variant="full"):
    """Proposed rule-based method (with ablation variants), FRONT fallback when no keypoints."""
    out = []
    for r in rows:
        if r["kxy"] is None:
            out.append(L2I["FRONT"]); continue
        kxy, kcf = r["kxy"].astype(float).copy(), r["kcf"].astype(float).copy()
        if rng is not None:
            if noise_px:
                kxy += rng.normal(0, noise_px, kxy.shape)
            if drop_frac:
                kcf[rng.random(17) < drop_frac] = 0.0
        lab = rule_variant(kxy, kcf, variant)
        out.append(L2I.get(lab, L2I["FRONT"]))  # UNKNOWN -> FRONT fallback
    return np.array(out)


def rule_variant(xy, conf, variant):
    N, LE, RE, LA, RA, LS, RS = range(7)
    if variant == "full":
        return fd.yaw_from_keypoints(xy, conf)
    if variant == "no_profile":          # (a) one-ear profile rule removed
        return fd._yaw_core(xy, conf, fd.KP_CONF, fd.YAW_THR)
    v = conf > fd.KP_CONF
    face = v[N] or v[LE] or v[RE]
    if variant == "no_back_cue":         # (b) left/right-order back cue removed
        if not face:
            lab = "BACK" if (v[LA] or v[RA] or v[LS] or v[RS]) else "UNKNOWN"
            if lab == "BACK" and (conf[LA] > fd.EAR_CONF) != (conf[RA] > fd.EAR_CONF):
                return "LEFT" if conf[LA] > fd.EAR_CONF else "RIGHT"
            return lab
        if not v[N]:
            return "LEFT" if v[LE] and not v[RE] else "RIGHT" if v[RE] else "UNKNOWN"
        nx = xy[N, 0]
        for a, b in ((LA, RA), (LE, RE)):
            if v[a] and v[b]:
                half = abs(xy[a, 0] - xy[b, 0]) / 2 + 1e-6
                r = (nx - (xy[a, 0] + xy[b, 0]) / 2) / half * (0.5 if a == LE else 1.0)
                return "LEFT" if r < -fd.YAW_THR else "RIGHT" if r > fd.YAW_THR else "FRONT"
        if v[LA] != v[RA]:
            return "LEFT" if nx < (xy[LA, 0] if v[LA] else xy[RA, 0]) else "RIGHT"
        return "FRONT"
    if variant == "eyes_only":           # (c) ear geometry removed, eyes decide yaw
        lab = fd.yaw_from_keypoints(xy, conf)
        if lab in ("FRONT", "LEFT", "RIGHT") and v[N] and v[LE] and v[RE]:
            half = abs(xy[LE, 0] - xy[RE, 0]) / 2 + 1e-6
            r = (xy[N, 0] - (xy[LE, 0] + xy[RE, 0]) / 2) / half * 0.5
            return "LEFT" if r < -fd.YAW_THR else "RIGHT" if r > fd.YAW_THR else "FRONT"
        return lab
    raise ValueError(variant)


# ------------------------------------------------------------------ metrics
def per_class(y, p):
    out = {}
    for c in LABELS:
        i = L2I[c]
        tp = int(((p == i) & (y == i)).sum()); fp = int(((p == i) & (y != i)).sum())
        fn = int(((p != i) & (y == i)).sum())
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        out[c] = {"precision": round(P, 3), "recall": round(R, 3),
                  "f1": round(2 * P * R / max(P + R, 1e-9), 3), "support": int((y == i).sum())}
    return out


def macro_f1(y, p):
    return float(np.mean([v["f1"] for v in per_class(y, p).values()]))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def mcnemar(y, pa, pb):
    """Exact McNemar: pa vs pb (binary correct/incorrect)."""
    from scipy.stats import binomtest
    a, b = (pa == y), (pb == y)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    n = n01 + n10
    p = binomtest(min(n01, n10), n, 0.5).pvalue if n else 1.0
    return {"n10_only_A_correct": n10, "n01_only_B_correct": n01, "p_value": round(float(p), 5)}


# ------------------------------------------------------------------ models
def make_models(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                 random_state=seed, n_jobs=2, verbosity=0, eval_metric="mlogloss"),
        "MLP": MLPClassifier((128, 64), max_iter=400, random_state=seed, early_stopping=True),
    }


def model_size_bytes(m):
    import io
    b = io.BytesIO(); pickle.dump(m, b)
    return b.getbuffer().nbytes


if __name__ == "__main__":
    tr_rows, te_rows = load_split("trainval"), load_split("test")
    Xtr, ytr, htr = build_xy(tr_rows)
    Xte, yte, hte = build_xy(te_rows)
    res = {"train_n": len(ytr), "test_n": len(yte),
           "train_missing_kp": int((~htr).sum()), "test_missing_kp": int((~hte).sum()),
           "train_dist": {l: int((ytr == L2I[l]).sum()) for l in LABELS},
           "test_dist": {l: int((yte == L2I[l]).sum()) for l in LABELS},
           "seeds": SEEDS, "models": {}}

    # ---- proposed (deterministic) ----
    t0 = time.perf_counter(); prop = rule_predict(te_rows); t_inf = time.perf_counter() - t0
    acc = float((prop == yte).mean())
    res["models"]["Proposed (rule-based)"] = {
        "acc_mean": round(acc, 4), "acc_std": 0.0, "macro_f1_mean": round(macro_f1(yte, prop), 4),
        "macro_f1_std": 0.0, "wilson_95ci": wilson(int((prop == yte).sum()), len(yte)),
        "train_s": 0.0, "infer_ms_per_1000": round(1000 * t_inf / len(yte) * 1000, 2),
        "size_kb": 0.0, "params": "7 thresholds/rules",
        "per_class": per_class(yte, prop)}
    preds_by_model = {"Proposed (rule-based)": prop}

    # ---- five baselines, 5 seeds ----
    mlp_curve = None
    for name in make_models(0):
        accs, f1s, t_tr, t_in, sizes = [], [], [], [], []
        last_pred = None
        for seed in SEEDS:
            m = make_models(seed)[name]
            t0 = time.perf_counter(); m.fit(Xtr, ytr); t_tr.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); p = m.predict(Xte); t_in.append(time.perf_counter() - t0)
            accs.append(float((p == yte).mean())); f1s.append(macro_f1(yte, p))
            sizes.append(model_size_bytes(m)); last_pred = p
            if name == "MLP" and seed == 0:
                mlp_curve = {"loss": list(map(float, m.loss_curve_)),
                             "val_acc": list(map(float, m.validation_scores_))}
        k = int((last_pred == yte).sum())
        res["models"][name] = {
            "acc_mean": round(float(np.mean(accs)), 4), "acc_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4), "macro_f1_std": round(float(np.std(f1s)), 4),
            "wilson_95ci": wilson(k, len(yte)),
            "train_s": round(float(np.mean(t_tr)), 2),
            "infer_ms_per_1000": round(float(np.mean(t_in)) / len(yte) * 1000 * 1000, 2),
            "size_kb": round(float(np.mean(sizes)) / 1024, 1),
            "per_class": per_class(yte, last_pred)}
        preds_by_model[name] = last_pred
        print(name, res["models"][name]["acc_mean"], "+/-", res["models"][name]["acc_std"], flush=True)
    res["mlp_curve"] = mlp_curve

    # ---- statistics: proposed vs each baseline ----
    res["mcnemar_vs_proposed"] = {n: mcnemar(yte, prop, p) for n, p in preds_by_model.items()
                                  if n != "Proposed (rule-based)"}

    # ---- confusion matrix of proposed and of best baseline ----
    best = max((n for n in preds_by_model if n != "Proposed (rule-based)"),
               key=lambda n: res["models"][n]["acc_mean"])
    res["best_baseline"] = best

    def cm(p):
        return [[int(((yte == i) & (p == j)).sum()) for j in range(4)] for i in range(4)]
    res["confusion"] = {"labels": LABELS, "Proposed (rule-based)": cm(prop), best: cm(preds_by_model[best])}

    # ---- ablation of the proposed method ----
    res["ablation"] = {}
    for variant, desc in [("full", "complete method"), ("no_profile", "one-ear profile rule removed"),
                          ("no_back_cue", "left/right-order back cue removed"),
                          ("eyes_only", "ear geometry removed (eyes decide yaw)")]:
        p = rule_predict(te_rows, variant=variant)
        res["ablation"][variant] = {"desc": desc, "acc": round(float((p == yte).mean()), 4),
                                    "macro_f1": round(macro_f1(yte, p), 4),
                                    "back_recall": per_class(yte, p)["BACK"]["recall"],
                                    "left_recall": per_class(yte, p)["LEFT"]["recall"],
                                    "right_recall": per_class(yte, p)["RIGHT"]["recall"]}
        print("ablation", variant, res["ablation"][variant]["acc"], flush=True)

    # ---- robustness: noise + dropout (5 seeds each), all six methods ----
    rob = {"noise_px": [0, 2, 5, 10], "drop_frac": [0.0, 0.1, 0.3], "methods": {}}
    base_models = {}  # train once per seed on clean data
    for seed in SEEDS:
        base_models[seed] = make_models(seed)
        for m in base_models[seed].values():
            m.fit(Xtr, ytr)
    for name in list(res["models"]):
        rob["methods"][name] = {"noise_f1": [], "drop_f1": []}
        for s_px in rob["noise_px"]:
            f1s = []
            for seed in SEEDS:
                rng = np.random.default_rng(100 + seed)
                if name == "Proposed (rule-based)":
                    p = rule_predict(te_rows, noise_px=s_px, rng=rng)
                else:
                    Xn, _, _ = build_xy(te_rows, noise_px=s_px, rng=rng)
                    p = base_models[seed][name].predict(Xn)
                f1s.append(macro_f1(yte, p))
            rob["methods"][name]["noise_f1"].append(round(float(np.mean(f1s)), 4))
        for dr in rob["drop_frac"]:
            f1s = []
            for seed in SEEDS:
                rng = np.random.default_rng(200 + seed)
                if name == "Proposed (rule-based)":
                    p = rule_predict(te_rows, drop_frac=dr, rng=rng)
                else:
                    Xn, _, _ = build_xy(te_rows, drop_frac=dr, rng=rng)
                    p = base_models[seed][name].predict(Xn)
                f1s.append(macro_f1(yte, p))
            rob["methods"][name]["drop_f1"].append(round(float(np.mean(f1s)), 4))
        print("robustness", name, rob["methods"][name], flush=True)
    res["robustness"] = rob

    # ---- robustness: reduced training data (ML only; proposed needs none) ----
    red = {"fractions": [0.1, 0.25, 0.5, 1.0], "methods": {}}
    for name in make_models(0):
        red["methods"][name] = []
        for fr in red["fractions"]:
            accs = []
            for seed in SEEDS:
                rng = np.random.default_rng(300 + seed)
                idx = rng.choice(len(ytr), max(40, int(fr * len(ytr))), replace=False)
                m = make_models(seed)[name]
                m.fit(Xtr[idx], ytr[idx])
                accs.append(float((m.predict(Xte) == yte).mean()))
            red["methods"][name].append(round(float(np.mean(accs)), 4))
    red["proposed_const"] = res["models"]["Proposed (rule-based)"]["acc_mean"]
    res["reduced_training"] = red
    print("reduced-training done", flush=True)

    # ---- explainability: permutation importance on best baseline (seed 0) ----
    from sklearn.inspection import permutation_importance
    bm = base_models[0][best]
    imp = permutation_importance(bm, Xte, yte, n_repeats=10, random_state=0, n_jobs=2)
    order = np.argsort(-imp.importances_mean)[:12]
    res["permutation_importance_top12"] = [
        {"feature": FEAT_NAMES[i], "mean": round(float(imp.importances_mean[i]), 4),
         "std": round(float(imp.importances_std[i]), 4)} for i in order]

    out = ROOT / "eval" / "results_facing_baselines.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"Saved {out}")
