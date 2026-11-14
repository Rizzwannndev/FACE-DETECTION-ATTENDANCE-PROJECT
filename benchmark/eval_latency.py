"""Latency benchmark on a simulated 30 fps webcam stream built from LFW images.

Each trial is one "person stepping in": PRE_EMPTY frames of empty background,
then FACE_FRAMES frames of one LFW image embedded in a 640x480 frame with
small per-frame jitter (shift, scale, brightness, sensor noise).

Time model (virtual clock, real measured processing):
  * frame i is captured at i / FPS
  * the loop always processes the newest frame not yet processed; if processing
    takes longer than a frame period, frames are dropped (as with a camera that
    keeps only its latest frame; a buffering camera would be slower still)
  * processing time = real wall-clock time of RecognitionTracker.process()
  * T_recog = (virtual time when identity is confirmed) - (capture time of the
    first frame with a detected face), computed by the tracker itself.
The window drawing (render) is timed separately; imshow/waitKey are not
included because they need a display (they are included in benchmark/live_latency.py).

Outputs (results/):
  latency_ladder.csv            one row per optimisation step (cumulative)
  latency_frames_<step>.csv     per-frame stage timings
  latency_trials_<step>.csv     per-trial T_recog and outcome
  confirm_n_sweep.csv           T_recog / errors vs N for the final pipeline
  render_timing.csv             drawing cost, baseline vs optimized
  environment.json

A second, controlled stream uses ORL (64x64 crops padded and upscaled to
288x288); its outputs carry an "_orl" suffix.

Usage: python benchmark/eval_latency.py [--genuine 120] [--impostor 40] [--dataset both|lfw|orl] [--steps 0,8]
"""

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import common as C
import pipeline as P
import eval_accuracy as A

FPS = 30.0
PRE_EMPTY = 5
FACE_FRAMES = 40

B = P.BASELINE
S1 = replace(B, name="s1_single_search", single_search=True)
S2 = replace(S1, name="s2_gray_dsp_2500", color_features=False, blur_full_frame=False, blur_ksize=3,
             normalize=True)
S3 = replace(S2, name="s3_detect_half", detect_scale=0.5, min_neighbors=6)
S4 = replace(S3, name="s4_pca", use_pca=True)
S5 = replace(S4, name="s5_largest_face", largest_face_only=True)
S6 = replace(S5, name="s6_roi_tracking", roi_tracking=True)
S7 = replace(S6, name="s7_clahe_k2", equalization="clahe", k=2)
S8 = replace(S7, name="s8_consecutive_N", confirm_rule="consecutive")
FINAL = S8
LADDER = [
    (B, "0. Baseline (original code)"),
    (S1, "1. One neighbour search per face (numpy)"),
    (S2, "2. Gray first, Gaussian on crop, HE, [0,1], 2,500-dim"),
    (S3, "3. Haar on 0.5x downscaled frame"),
    (S4, "4. PCA (Eigenfaces, 95% variance)"),
    (S5, "5. Recognise largest face only"),
    (S6, "6. ROI search around last box"),
    (S7, "7. CLAHE + K=2 (chosen on inner validation)"),
    (S8, "8. N=5 consecutive-frame confirmation (final)"),
]


_stream_feat = {}


def stream_dataset(ds):
    """(base images, labels, scale, face_slice) for the simulated stream."""
    if ds == "lfw":
        imgs, y, _ = A.dataset("lfw")
        return imgs, y, C.LFW_SCALE, C.LFW_SLICE
    imgs, y, _ = A.dataset("orl")
    return np.array([C.orl_base(im) for im in imgs]), y, C.ORL_SCALE, C.ORL_SLICE


def fit_enrolled(cfg, ds="lfw"):
    """Enrolled model on the open-set split of `ds`; threshold chosen on validation.
    Enrollment features go through the same detector as the stream frames."""
    imgs, y, scale, sl = stream_dataset(ds)
    if ds == "lfw":
        X, _ = A.features("lfw", cfg)
    else:
        key = tuple(getattr(cfg, f) for f in A.FEATURE_FIELDS)
        if key not in _stream_feat:
            _stream_feat[key] = C.lfw_features(cfg, imgs, scale, sl)[0]
        X = _stream_feat[key]
    pr = A.PROTOCOL[ds]
    sp = C.open_split(y, pr["unknown_frac"], pr["enroll"], pr["val"])
    rec = P.Recognizer(cfg).fit(X[sp["enroll"]], y[sp["enroll"]].astype(str))
    # Every step (baseline included) gets its threshold from the validation split.
    # The shipped baseline value 4000 rejects ~98% of genuine LFW faces (see
    # accuracy_main.csv, baseline@4000), which would leave almost no trials to time.
    _, dg = rec.predict_with_distance(X[sp["val_gen"]])
    _, di = rec.predict_with_distance(X[sp["val_imp"]])
    thr, _, _ = A.choose_threshold(dg, di)
    rec.threshold = thr
    return rec, sp, y


class VClock:
    def __init__(self):
        self.v0 = 0.0
        self.r0 = time.perf_counter()

    def start(self, v):
        self.v0, self.r0 = v, time.perf_counter()

    def __call__(self):
        return self.v0 + (time.perf_counter() - self.r0)


def make_trials(sp, y, n_gen, n_imp, seed=C.SEED):
    rng = np.random.default_rng(seed)
    gen = rng.choice(sp["test_gen"], min(n_gen, len(sp["test_gen"])), replace=False)
    imp = rng.choice(sp["test_imp"], min(n_imp, len(sp["test_imp"])), replace=False)
    return [(int(i), True) for i in gen] + [(int(i), False) for i in imp]


def trial_frames(img, trial_seed, scale):
    rng = np.random.default_rng(trial_seed)
    frames = [C.background() for _ in range(PRE_EMPTY)]
    frames += [C.embed(img, rng, scale=scale)[0] for _ in range(FACE_FRAMES)]
    return frames


def run_stream(cfg, rec, trials, imgs, y, tag, scale=C.LFW_SCALE):
    T = 1.0 / FPS
    frame_rows, trial_rows = [], []
    clock = VClock()
    for t_i, (idx, genuine) in enumerate(trials):
        frames = trial_frames(imgs[idx], 1000 + t_i, scale)
        tracker = P.RecognitionTracker(cfg, rec, clock=clock)
        now, last = 0.0, -1
        t_recog, conf_label = np.nan, None
        while True:
            i = max(last + 1, int(np.floor(now / T + 1e-9)))
            if i >= len(frames):
                break
            start = max(now, i * T)
            clock.start(start)
            res = tracker.process(frames[i].copy(), i * T)
            now = clock()
            last = i
            frame_rows.append({"trial": t_i, "frame": i, "capture_ts": i * T, "start_ts": start, "end_ts": now,
                               "detected": bool(res.boxes), "raw_label": res.raw_label, "state": res.state,
                               **res.stage_ms})
            if res.just_confirmed and conf_label is None:
                t_recog, conf_label = res.t_recog, res.label
        true = str(y[idx])
        trial_rows.append({"trial": t_i, "genuine": genuine, "true_label": true if genuine else "(impostor)",
                           "confirmed_label": conf_label, "t_recog_s": t_recog,
                           "correct": genuine and conf_label == true,
                           "wrong": conf_label is not None and (not genuine or conf_label != true)})
    fr = pd.DataFrame(frame_rows)
    tr = pd.DataFrame(trial_rows)
    fr.to_csv(os.path.join(C.RESULTS, f"latency_frames_{tag}.csv"), index=False)
    tr.to_csv(os.path.join(C.RESULTS, f"latency_trials_{tag}.csv"), index=False)
    return fr, tr


def summarize(cfg, label, fr, tr, rec):
    face = fr[fr.detected]
    tf = C.summarize(face.total_ms)
    g = tr[tr.genuine]
    imp = tr[~tr.genuine]
    tg = C.summarize(g.t_recog_s[g.confirmed_label.notna()] * 1e3)
    tc = C.summarize(g.t_recog_s[g.correct] * 1e3)
    vt = fr.groupby("trial").end_ts.max().sum()
    return {"step": label, "config": cfg.name, "threshold": rec.threshold,
            "T_frame_mean_ms": tf["mean"], "T_frame_median_ms": tf["median"], "T_frame_p95_ms": tf["p95"],
            "gray_ms": face.gray_ms.mean(), "detect_ms": face.detect_ms.mean(),
            "features_ms": face.features_ms.mean(), "classify_ms": face.classify_ms.mean(),
            "T_frame_noface_mean_ms": fr[~fr.detected].total_ms.mean(),
            "processed_fps": len(fr) / vt,
            "T_recog_mean_ms": tg["mean"], "T_recog_median_ms": tg["median"], "T_recog_p95_ms": tg["p95"],
            "T_recog_correct_median_ms": tc["median"],
            "genuine_confirm_rate": g.confirmed_label.notna().mean(),
            "genuine_correct_rate": g.correct.mean(),
            "genuine_wrong_rate": g.wrong.mean(),
            "impostor_false_confirm_rate": imp.wrong.mean() if len(imp) else np.nan,
            "n_genuine": len(g), "n_impostor": len(imp)}


def n_sweep(cfg, fr, tr, ns=range(1, 9)):
    """Applies the consecutive-N rule to the recorded per-frame labels. The frame
    timeline does not depend on N, so this is exact for every N."""
    rows = []
    for n in ns:
        c = replace(cfg, confirm_frames=n)
        res = []
        for t_i, g in fr.groupby("trial"):
            conf = P.Confirmer(c)
            first, lab, tr_ms = None, None, np.nan
            for r in g.itertuples():
                if not r.detected:
                    continue
                if first is None:
                    first = r.capture_ts
                l, ok = conf.update(r.raw_label)
                if ok:
                    lab, tr_ms = l, (r.end_ts - first) * 1e3
                    break
            info = tr.loc[tr.trial == t_i].iloc[0]
            true = info.true_label
            res.append((info.genuine, lab, tr_ms, info.genuine and lab == true,
                        lab is not None and (not info.genuine or lab != true)))
        d = pd.DataFrame(res, columns=["genuine", "label", "t", "correct", "wrong"])
        gg, ii = d[d.genuine], d[~d.genuine]
        s = C.summarize(gg.t[gg.label.notna()])
        rows.append({"N": n, "T_recog_mean_ms": s["mean"], "T_recog_median_ms": s["median"],
                     "T_recog_p95_ms": s["p95"], "genuine_confirm_rate": gg.label.notna().mean(),
                     "genuine_correct_rate": gg.correct.mean(), "genuine_wrong_rate": gg.wrong.mean(),
                     "impostor_false_confirm_rate": ii.wrong.mean()})
    return pd.DataFrame(rows)


def render_timing(imgs, reps=300):
    from display import load_background, render, render_baseline
    frame, box = C.embed(imgs[0])
    res = P.FrameResult([box], "Someone", 1.0, "recognizing", 0.1, False, None, {}, "Someone")
    bg = load_background()
    out = {}
    for name, fn in (("baseline", lambda f: render_baseline(f, res, bg)),
                     ("optimized", lambda f: render(f, res, bg, 30.0))):
        ts = []
        for _ in range(reps):
            f = frame.copy()
            t = time.perf_counter()
            fn(f)
            ts.append((time.perf_counter() - t) * 1e3)
        out[name] = C.summarize(ts)
    pd.DataFrame(out).T.to_csv(os.path.join(C.RESULTS, "render_timing.csv"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genuine", type=int, default=120)
    ap.add_argument("--impostor", type=int, default=40)
    ap.add_argument("--steps", default="all", help="comma-separated step indices, default all")
    ap.add_argument("--dataset", default="both", choices=["lfw", "orl", "both"])
    args = ap.parse_args()

    env = C.environment()
    with open(os.path.join(C.RESULTS, "environment.json"), "w") as f:
        json.dump(env, f, indent=2)
    print(env)

    datasets = ["lfw", "orl"] if args.dataset == "both" else [args.dataset]
    steps = range(len(LADDER)) if args.steps == "all" else [int(s) for s in args.steps.split(",")]
    for ds in datasets:
        imgs, _, scale, _ = stream_dataset(ds)
        sfx = "" if ds == "lfw" else "_orl"
        rows = []
        final = None
        for si in steps:
            cfg, label = LADDER[si]
            rec, sp, yy = fit_enrolled(cfg, ds)
            trials = make_trials(sp, yy, args.genuine, args.impostor)
            print(f"[{ds}] {label}: {len(trials)} trials, threshold={rec.threshold:.4g}")
            # warm-up (first-call allocations, cascade caches)
            P.RecognitionTracker(cfg, rec).process(C.embed(imgs[0], scale=scale)[0], 0.0)
            fr, tr = run_stream(cfg, rec, trials, imgs, yy.astype(str), cfg.name + sfx, scale)
            s = summarize(cfg, label, fr, tr, rec)
            s["dataset"] = ds
            rows.append(s)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
            if cfg is FINAL:
                final = (cfg, fr, tr)
        ladder = pd.DataFrame(rows)
        path = os.path.join(C.RESULTS, f"latency_ladder{sfx}.csv")
        if args.steps != "all" and os.path.exists(path):
            old = pd.read_csv(path)
            ladder = pd.concat([old[~old.config.isin(ladder.config)], ladder]).sort_values("step")
        ladder.to_csv(path, index=False)
        if final is not None:
            sw = n_sweep(*final)
            sw.to_csv(os.path.join(C.RESULTS, f"confirm_n_sweep{sfx}.csv"), index=False)
            print(sw.to_string())
    imgs, _, _, _ = stream_dataset("lfw")
    print(render_timing(imgs))


if __name__ == "__main__":
    main()
