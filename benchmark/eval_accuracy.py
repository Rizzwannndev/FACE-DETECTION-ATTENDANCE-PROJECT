"""Offline accuracy evaluation on ORL and LFW with the live pipeline's code.

Outputs (results/):
  accuracy_main.csv        baseline vs optimized, closed + open set, per dataset
  ablation.csv             DSP / classifier ablation of the optimized pipeline
  pca_curve.csv            closed-set accuracy vs number of PCA components
  roc_<dataset>_<cfg>.csv  FAR / FRR sweep on the open-set test split
  thresholds.json          unknown thresholds chosen on the validation split
  splits.json              split sizes

Usage: python benchmark/eval_accuracy.py [--quick]
"""

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import common as C
import pipeline as P

FEATURE_FIELDS = ("color_features", "blur_full_frame", "blur_ksize", "equalization", "normalize",
                  "face_size", "detect_scale", "scale_factor", "min_neighbors", "min_size")

_data = {}
_feat_cache = {}

PROTOCOL = {
    # closed-set train fraction per identity; open set: unknown id fraction, enroll / val fractions
    "orl": {"closed_train": 0.5, "unknown_frac": 0.25, "enroll": 0.5, "val": 0.2},
    "lfw": {"closed_train": 0.6, "unknown_frac": 0.25, "enroll": 0.5, "val": 0.2},
}


def dataset(name):
    if name not in _data:
        _data[name] = C.load_orl() if name == "orl" else C.load_lfw()
    return _data[name]


def features(name, cfg):
    key = (name,) + tuple(getattr(cfg, f) for f in FEATURE_FIELDS)
    if key not in _feat_cache:
        imgs, _, _ = dataset(name)
        t = time.perf_counter()
        fn = C.orl_features if name == "orl" else C.lfw_features
        X, det = fn(cfg, imgs)
        print(f"  features {name}/{cfg.name}: {X.shape} detect-rate={det.mean():.3f} "
              f"({time.perf_counter() - t:.1f}s)")
        _feat_cache[key] = (X, det)
    return _feat_cache[key]


def choose_threshold(d_gen, d_imp):
    """Threshold minimising the balanced error (FAR + FRR) / 2 on validation data."""
    cand = np.unique(np.concatenate([d_gen, d_imp]))
    cand = np.concatenate([cand, [cand[-1] * 1.01 + 1e-9]])
    frr = np.searchsorted(np.sort(d_gen), cand, side="right")   # accepted genuine (d <= t)
    frr = 1 - frr / len(d_gen)
    far = np.searchsorted(np.sort(d_imp), cand, side="right") / len(d_imp)
    i = int(np.argmin((far + frr) / 2))
    return float(cand[i]), float(far[i]), float(frr[i])


def closed_set(name, cfg):
    X, det = features(name, cfg)
    _, y, _ = dataset(name)
    tr, te = C.closed_split(y, PROTOCOL[name]["closed_train"])
    rec = P.Recognizer(replace(cfg, unknown_threshold=np.inf)).fit(X[tr], y[tr])
    pred, _ = rec.predict_with_distance(X[te])
    p, r, f, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
    return {"rank1_acc": accuracy_score(y[te], pred), "macro_precision": p, "macro_recall": r,
            "macro_f1": f, "n_train": len(tr), "n_test": len(te),
            "detect_rate": float(det.mean()), "pca_components": rec.n_components,
            "pca_explained_var": rec.explained_variance}


def open_set(name, cfg, fixed_threshold=None, save_roc=False):
    X, _ = features(name, cfg)
    _, y, _ = dataset(name)
    pr = PROTOCOL[name]
    sp = C.open_split(y, pr["unknown_frac"], pr["enroll"], pr["val"])
    rec = P.Recognizer(cfg).fit(X[sp["enroll"]], y[sp["enroll"]])

    def dist(idx):
        lab, d = rec.predict_with_distance(X[idx])
        return lab, d

    _, dvg = dist(sp["val_gen"])
    _, dvi = dist(sp["val_imp"])
    thr, vfar, vfrr = choose_threshold(dvg, dvi)
    if fixed_threshold is not None:
        thr = fixed_threshold
    lg, dtg = dist(sp["test_gen"])
    _, dti = dist(sp["test_imp"])
    acc_gen = dtg <= thr
    correct_gen = acc_gen & (lg == y[sp["test_gen"]])
    far = float((dti <= thr).mean())
    frr = float((~acc_gen).mean())
    res = {"threshold": thr, "val_far": vfar, "val_frr": vfrr, "test_far": far, "test_frr": frr,
           "test_misid_rate": float((acc_gen & ~correct_gen).mean()),
           "test_genuine_correct_accept": float(correct_gen.mean()),
           "open_set_accuracy": float((correct_gen.sum() + (dti > thr).sum()) / (len(dtg) + len(dti))),
           "n_enroll": len(sp["enroll"]), "n_val_gen": len(sp["val_gen"]), "n_val_imp": len(sp["val_imp"]),
           "n_test_gen": len(sp["test_gen"]), "n_test_imp": len(sp["test_imp"]),
           "n_known_ids": len(sp["known_ids"]), "n_unknown_ids": len(sp["unknown_ids"])}
    if save_roc:
        ts = np.unique(np.concatenate([dtg, dti]))
        ts = ts[np.linspace(0, len(ts) - 1, min(400, len(ts))).astype(int)]
        roc = pd.DataFrame({"threshold": ts,
                            "far": [(dti <= t).mean() for t in ts],
                            "frr": [(dtg > t).mean() for t in ts],
                            "correct_accept": [((dtg <= t) & (lg == y[sp["test_gen"]])).mean() for t in ts]})
        roc.to_csv(os.path.join(C.RESULTS, f"roc_{name}_{cfg.name}.csv"), index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip ablation + PCA curve")
    args = ap.parse_args()

    rows, thresholds, splits = [], {}, {}
    for name in ("orl", "lfw"):
        for cfg in (P.BASELINE, P.OPTIMIZED):
            print(f"[{name}] {cfg.name}")
            r = {"dataset": name, "config": cfg.name, **closed_set(name, cfg)}
            o = open_set(name, cfg, save_roc=True)
            r.update({f"open_{k}": v for k, v in o.items()})
            rows.append(r)
            thresholds[f"{name}/{cfg.name}"] = o["threshold"]
            splits[name] = {k: v for k, v in o.items() if k.startswith("n_")}
            if cfg.name == "baseline":
                o4 = open_set(name, cfg, fixed_threshold=4000.0)
                rows.append({"dataset": name, "config": "baseline@4000",
                             **{f"open_{k}": v for k, v in o4.items()}})
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS, "accuracy_main.csv"), index=False)
    with open(os.path.join(C.RESULTS, "thresholds.json"), "w") as f:
        json.dump(thresholds, f, indent=2)
    with open(os.path.join(C.RESULTS, "splits.json"), "w") as f:
        json.dump({"seed": C.SEED, "protocol": PROTOCOL, "lfw_max_per_id": C.LFW_MAX_PER_ID,
                   "lfw_min_per_id": C.LFW_MIN_PER_ID, "open_set_sizes": splits}, f, indent=2)
    print(pd.DataFrame(rows).to_string())

    if args.quick:
        return

    O = P.OPTIMIZED
    variants = [
        ("optimized (CLAHE, blur 3x3, PCA 95%, K=2, 50x50)", O),
        ("no Gaussian blur", replace(O, blur_ksize=0)),
        ("Gaussian 5x5", replace(O, blur_ksize=5)),
        ("no equalisation", replace(O, equalization="none")),
        ("global HE instead of CLAHE", replace(O, equalization="he")),
        ("no PCA (2,500-dim)", replace(O, use_pca=False)),
        ("PCA 90% variance", replace(O, pca_variance=0.90)),
        ("PCA 99% variance", replace(O, pca_variance=0.99)),
        ("K=1", replace(O, k=1)),
        ("K=3", replace(O, k=3)),
        ("K=5", replace(O, k=5)),
        ("K=7", replace(O, k=7)),
        ("32x32 features", replace(O, face_size=32)),
        ("no [0,1] normalisation", replace(O, normalize=False)),
    ]
    abl = []
    for name in ("orl", "lfw"):
        for label, cfg in variants:
            cfg = replace(cfg, name="ablation")
            print(f"[ablation {name}] {label}")
            c = closed_set(name, cfg)
            o = open_set(name, cfg)
            abl.append({"dataset": name, "variant": label, "rank1_acc": c["rank1_acc"],
                        "macro_f1": c["macro_f1"], "pca_components": c["pca_components"],
                        "open_test_far": o["test_far"], "open_test_frr": o["test_frr"],
                        "open_set_accuracy": o["open_set_accuracy"]})
    pd.DataFrame(abl).to_csv(os.path.join(C.RESULTS, "ablation.csv"), index=False)
    print(pd.DataFrame(abl).to_string())

    curve = []
    for name in ("orl", "lfw"):
        for n in (5, 10, 20, 30, 40, 60, 80, 100, 150, 200):
            cfg = replace(O, name="pca", pca_variance=float(n))
            c = closed_set(name, cfg)
            curve.append({"dataset": name, "n_components": c["pca_components"],
                          "explained_var": c["pca_explained_var"], "rank1_acc": c["rank1_acc"],
                          "macro_f1": c["macro_f1"]})
        c = closed_set(name, replace(O, name="pca", use_pca=False))
        curve.append({"dataset": name, "n_components": 2500, "explained_var": 1.0,
                      "rank1_acc": c["rank1_acc"], "macro_f1": c["macro_f1"]})
    pd.DataFrame(curve).to_csv(os.path.join(C.RESULTS, "pca_curve.csv"), index=False)
    print(pd.DataFrame(curve).to_string())


if __name__ == "__main__":
    main()
