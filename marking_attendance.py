"""Live face recognition attendance (optimized DSP + PCA + KNN pipeline).

Keys:  W = mark attendance for the confirmed person,  Q = quit.

The on-screen timer shows the end-to-end recognition latency T_recog: from the
capture time of the first frame in which a face was detected to the moment the
identity is confirmed (N consecutive frames agreeing on the same known person).

Options:
  --timing-csv PATH   write per-frame stage timings to CSV
  --threshold X       override the unknown-rejection threshold
  --confirm-frames N  frames needed to confirm (default 5)
  --camera I          camera index (default 0)
  --no-tts            disable voice feedback

The original implementation is kept in baseline/marking_attendance.py.
"""

import argparse
import csv
import os
import time
from dataclasses import replace
from datetime import datetime

import cv2

import pipeline as P
from display import load_background, render

ATTENDANCE_DIR = os.path.join(P.BASE_DIR, "Attendance")
NAMES_COL = ["Name of Student", "Time when attendance marked"]


def open_camera(index, width=640, height=480, fps=30):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def mark(name):
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    now = datetime.now()
    path = os.path.join(ATTENDANCE_DIR, f"Attendance_{now.strftime('%d-%m-%Y')}.csv")
    exists = os.path.isfile(path)
    with open(path, "a" if exists else "w", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(NAMES_COL)
        w.writerow([name, now.strftime("%H-%M-%S")])
    return path


def build_tracker(args):
    cfg = P.OPTIMIZED
    if args.confirm_frames:
        cfg = replace(cfg, confirm_frames=args.confirm_frames)
    rec = P.load_model(P.OPTIMIZED)
    if args.threshold is not None:
        rec.threshold = args.threshold
    rec.cfg = cfg
    return P.RecognitionTracker(cfg, rec), rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--confirm-frames", type=int, default=None)
    ap.add_argument("--timing-csv", default=None)
    ap.add_argument("--no-tts", action="store_true")
    args = ap.parse_args()

    if not (os.path.isfile(P.FACES_PATH) and os.path.isfile(P.NAMES_PATH)):
        raise SystemExit("No enrolled faces found. Run `python main.py` first.")
    X, _ = P.load_training_data()
    if X.shape[1] != P.OPTIMIZED.face_size ** 2:
        raise SystemExit(f"data/facesData.pkl holds {X.shape[1]}-dim features from the old version. "
                         "Run `python migrate_data.py` once (or re-enroll with main.py).")

    tracker, rec = build_tracker(args)
    print(f"Model: {len(rec.Z)} samples, {len(rec.classes)} people, "
          f"PCA {rec.n_components} comps, threshold {rec.threshold:.3f}, N={tracker.cfg.confirm_frames}")
    speaker = None if args.no_tts else P.Speaker()
    say = (lambda t: speaker.say(t)) if speaker else print

    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    bg = load_background()
    marked = set()  # in-session duplicate prevention

    log = None
    if args.timing_csv:
        log = open(args.timing_csv, "w", newline="")
        lw = csv.writer(log)
        lw.writerow(["frame", "capture_ts", "n_faces", "raw_label", "label", "state", "t_recog_s",
                     "gray_ms", "detect_ms", "features_ms", "classify_ms", "total_ms", "loop_ms"])

    frame_times, n, fps = [], 0, None
    t_prev = time.perf_counter()
    while True:
        ret, frame = cap.read()
        ts = time.perf_counter()
        if not ret:
            break
        res = tracker.process(frame, ts)
        if res.just_confirmed:
            print(f"Recognized {res.label} in {res.t_recog:.3f} s")

        frame_times.append(ts - t_prev)
        t_prev = ts
        if len(frame_times) >= 30:
            fps = len(frame_times) / sum(frame_times)
            frame_times.clear()

        cv2.imshow("WebCam", render(frame, res, bg, fps))
        key = cv2.waitKey(1) & 0xFF

        if log:
            s = res.stage_ms
            lw.writerow([n, f"{ts:.6f}", len(res.boxes), res.raw_label, res.label, res.state,
                         "" if res.t_recog is None else f"{res.t_recog:.4f}",
                         *(f"{s[k]:.3f}" for k in ("gray_ms", "detect_ms", "features_ms", "classify_ms", "total_ms")),
                         f"{(time.perf_counter() - ts) * 1e3:.3f}"])
        n += 1

        if key == ord("w"):
            if res.state == "recognized":
                if res.label in marked:
                    say(f"{res.label} is already marked")
                else:
                    mark(res.label)
                    marked.add(res.label)
                    say("Attendance Marked")
                tracker.reset()
            elif res.boxes and res.raw_label == P.UNKNOWN:
                say("Unknown person. Attendance not marked.")
            elif res.boxes:
                say("Please hold still")
            else:
                say("No face detected.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if log:
        log.close()


if __name__ == "__main__":
    main()
