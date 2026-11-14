"""Live recognition-latency trials with a real webcam (run this on the owner's laptop).

Procedure per trial:
  1. "STEP OUT": wait until no face has been seen for 1 s.
  2. "STEP IN":  walk into view and face the camera.
  3. The trial ends when identity is confirmed; T_recog is recorded.
Repeat for --trials M trials. Press Q to abort.

T_recog = time of confirmation - capture timestamp of the first frame with a
detected face (the same definition and code as the on-screen timer).
T_frame = per-frame processing (gray + detect + features + classify).
Real camera fps is measured from capture timestamps and logged.

Outputs: results/live/<run>_frames.csv, <run>_trials.csv, <run>_summary.json

Usage:
  python benchmark/live_latency.py --trials 20                 # optimized
  python benchmark/live_latency.py --trials 20 --baseline      # original pipeline
  python benchmark/live_latency.py --video clip.mp4 --trials 3 # test without a webcam
  options: --camera I, --confirm-frames N, --threshold X, --data-dir DIR, --no-window
"""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pipeline as P  # noqa: E402
from display import load_background, render  # noqa: E402
from marking_attendance import open_camera  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "live")
STEP_OUT_SECONDS = 1.0


def load_recognizer(cfg, data_dir, threshold):
    if cfg.name == "baseline":
        X, y = P.load_training_data(os.path.join(data_dir, "baseline", "facesData.pkl"),
                                    os.path.join(data_dir, "baseline", "names.pkl"))
    else:
        X, y = P.load_training_data(os.path.join(data_dir, "facesData.pkl"),
                                    os.path.join(data_dir, "names.pkl"))
    rec = P.Recognizer(cfg).fit(X, y)
    if threshold is not None:
        rec.threshold = threshold
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="video file instead of a camera (paced at its fps)")
    ap.add_argument("--confirm-frames", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--data-dir", default=P.DATA_DIR)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = P.BASELINE if args.baseline else P.OPTIMIZED
    if args.confirm_frames:
        cfg = replace(cfg, confirm_frames=args.confirm_frames)
    rec = load_recognizer(cfg, args.data_dir, args.threshold)
    tracker = P.RecognitionTracker(cfg, rec)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = open_camera(args.camera)
        src_fps = None
    if not cap.isOpened():
        raise SystemExit("Could not open video source")
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    req_fps = cap.get(cv2.CAP_PROP_FPS)

    os.makedirs(OUT_DIR, exist_ok=True)
    run = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{cfg.name}" + (f"_{args.tag}" if args.tag else "")
    bg = None if args.no_window else load_background()

    frames, trials = [], []
    phase = "step_out"       # step_out -> step_in
    last_face_ts = time.perf_counter()
    t_start = time.perf_counter()
    n = 0
    while len(trials) < args.trials:
        if args.video:  # pace a file like a camera
            target = t_start + n / src_fps
            while time.perf_counter() < target:
                pass
        ret, frame = cap.read()
        ts = time.perf_counter()
        if not ret:
            print("End of video source.")
            break

        if phase == "step_out":
            # don't let a face that is still in view start a trial
            gray = tracker.detector.to_gray(frame)
            faces = tracker.detector.detect(gray)
            if faces:
                last_face_ts = ts
            if ts - last_face_ts >= STEP_OUT_SECONDS:
                tracker.reset()
                tracker.detector.last_box = None
                phase = "step_in"
                print(f"Trial {len(trials) + 1}/{args.trials}: STEP IN")
            res = P.FrameResult(faces, "step out", np.nan, "waiting", 0.0, False, None,
                                {"gray_ms": 0, "detect_ms": 0, "features_ms": 0, "classify_ms": 0, "total_ms": 0})
        else:
            res = tracker.process(frame, ts)
            s = res.stage_ms
            frames.append({"trial": len(trials), "capture_ts": ts, "n_faces": len(res.boxes),
                           "raw_label": res.raw_label, "state": res.state, **s})
            if res.just_confirmed:
                trials.append({"trial": len(trials), "label": res.label, "t_recog_s": res.t_recog,
                               "first_face_ts": tracker.first_ts, "confirm_ts": tracker.first_ts + res.t_recog})
                print(f"  confirmed {res.label} in {res.t_recog:.3f} s - STEP OUT")
                phase = "step_out"
                last_face_ts = ts
        n += 1

        if bg is not None:
            msg = "STEP OUT of view" if phase == "step_out" else "STEP IN"
            cv2.putText(frame, f"Trial {len(trials) + 1}/{args.trials}: {msg}", (14, frame.shape[0] - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Live latency benchmark", render(frame, res, bg))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()

    fr = pd.DataFrame(frames)
    tr = pd.DataFrame(trials)
    fr.to_csv(os.path.join(OUT_DIR, f"{run}_frames.csv"), index=False)
    tr.to_csv(os.path.join(OUT_DIR, f"{run}_trials.csv"), index=False)

    def stats(a):
        a = np.asarray(a, float)
        if not len(a):
            return {}
        return {"n": len(a), "mean": a.mean(), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "min": a.min(), "max": a.max()}

    real_fps = None
    if len(fr) > 1:
        d = np.diff(fr.capture_ts.values)
        d = d[(d > 0) & (d < 0.5)]          # ignore gaps between trials
        real_fps = float(1.0 / np.median(d)) if len(d) else None
    face = fr[fr.n_faces > 0] if len(fr) else fr
    summary = {
        "config": cfg.name, "confirm_frames": cfg.confirm_frames, "threshold": rec.threshold,
        "source": args.video or f"camera {args.camera}", "resolution": [w, h],
        "requested_fps_reported_by_driver": req_fps, "measured_fps": real_fps,
        "T_recog_ms": {k: (v * 1e3 if k != "n" else v) for k, v in stats(tr.get("t_recog_s", [])).items()},
        "T_frame_ms": stats(face.total_ms) if len(face) else {},
        "stage_mean_ms": {k: float(face[k].mean()) for k in ("gray_ms", "detect_ms", "features_ms", "classify_ms")}
        if len(face) else {},
        "labels": tr.label.value_counts().to_dict() if len(tr) else {},
    }
    with open(os.path.join(OUT_DIR, f"{run}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    print(f"Saved to {OUT_DIR}/{run}_*")


if __name__ == "__main__":
    main()
