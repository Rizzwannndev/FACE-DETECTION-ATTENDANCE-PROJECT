"""Enroll one person: captures 100 face samples from the webcam.

Each sample is stored twice from the same detected face:
  data/facesData.pkl, data/names.pkl            optimized features (2,500-dim, gray, [0,1])
  data/baseline/facesData.pkl, names.pkl       original 7,500-dim colour features
so the baseline (baseline/marking_attendance.py) and the optimized system can
be compared on the same enrollment. The PCA + KNN model (data/model.pkl) is
retrained at the end.

Usage: python main.py [--name NAME] [--camera I]
"""

import argparse
import os

import cv2
import numpy as np

import pipeline as P
from marking_attendance import open_camera

N_SAMPLES = 100
EVERY = 5  # keep every 5th detected frame, as in the original script


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    name = args.name or input("Enter Your Name: ").strip()
    if not name:
        raise SystemExit("Name must not be empty.")

    if os.path.isfile(P.FACES_PATH):
        X, _ = P.load_training_data()
        if X.shape[1] != P.OPTIMIZED.face_size ** 2:
            raise SystemExit("data/facesData.pkl is in the old format. Run `python migrate_data.py` first.")

    cfg = P.OPTIMIZED
    det = P.FaceDetector(cfg)
    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    new, base = [], []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = det.to_gray(frame)
        for box in det.detect(gray):
            if len(new) < N_SAMPLES and i % EVERY == 0:
                new.append(P.extract_features(cfg, frame, gray, box))
                base.append(P.extract_features(P.BASELINE, frame, gray, box))
            i += 1
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (88, 255, 50), 2)
        cv2.putText(frame, f"Captured: {len(new)}/{N_SAMPLES}", (30, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (50, 50, 255), 1)
        cv2.imshow("Registering Face - Press Q to quit", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q") or len(new) == N_SAMPLES:
            break
    cap.release()
    cv2.destroyAllWindows()

    if not new:
        raise SystemExit("No face data captured. Exiting.")

    P.append_training_data(np.asarray(new, np.float32), name)
    P.append_training_data(np.asarray(base, np.uint8), name,
                           os.path.join(P.BASELINE_DATA_DIR, "facesData.pkl"),
                           os.path.join(P.BASELINE_DATA_DIR, "names.pkl"))
    rec = P.train_and_save_model(cfg)
    print(f"Successfully saved {len(new)} face samples for {name}. "
          f"Model: {len(rec.classes)} people, PCA {rec.n_components} components.")


if __name__ == "__main__":
    main()
