"""Builds a synthetic 30 fps clip and enrollment data to test benchmark/live_latency.py
without a webcam.

Enrollment: ORL persons 0-2, images 0-5 (through the live detector, both feature formats).
Clip: empty background, then each person's unseen image 8 (with jitter) for 2 s,
separated by 1.5 s of empty background.

Output: results/live/test_clip.mp4 and results/live/test_data/
Usage:  python tests/make_test_video.py
        python benchmark/live_latency.py --video results/live/test_clip.mp4 \
            --data-dir results/live/test_data --trials 3 --no-window --tag videotest
        (add --baseline for the original pipeline)
"""

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmark"))

import common as C  # noqa: E402
import pipeline as P  # noqa: E402

OUT = os.path.join(ROOT, "results", "live")
DATA = os.path.join(OUT, "test_data")


def main():
    os.makedirs(DATA, exist_ok=True)
    for f in ("facesData.pkl", "names.pkl", os.path.join("baseline", "facesData.pkl"),
              os.path.join("baseline", "names.pkl")):
        if os.path.exists(os.path.join(DATA, f)):
            os.remove(os.path.join(DATA, f))
    imgs, y, _ = C.load_orl()
    det = P.FaceDetector(P.OPTIMIZED)
    names = ["person_a", "person_b", "person_c"]
    for person, name in enumerate(names):
        new, base = [], []
        for im in imgs[y == person][:6]:
            frame = C.embed(C.orl_base(im), scale=C.ORL_SCALE, face_slice=C.ORL_SLICE)[0]
            det.last_box = None
            g = det.to_gray(frame)
            for b in det.detect(g):
                new.append(P.extract_features(P.OPTIMIZED, frame, g, b))
                base.append(P.extract_features(P.BASELINE, frame, g, b))
        P.append_training_data(np.asarray(new, np.float32), name,
                               os.path.join(DATA, "facesData.pkl"), os.path.join(DATA, "names.pkl"))
        P.append_training_data(np.asarray(base, np.uint8), name,
                               os.path.join(DATA, "baseline", "facesData.pkl"),
                               os.path.join(DATA, "baseline", "names.pkl"))

    path = os.path.join(OUT, "test_clip.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (C.FRAME_W, C.FRAME_H))
    rng = np.random.default_rng(C.SEED)
    for _ in range(45):
        vw.write(C.background())
    for person in range(len(names)):
        probe = C.orl_base(imgs[y == person][8])
        for _ in range(60):
            vw.write(C.embed(probe, rng, scale=C.ORL_SCALE, face_slice=C.ORL_SLICE)[0])
        for _ in range(45):
            vw.write(C.background())
    vw.release()
    print("wrote", path, "and", DATA)


if __name__ == "__main__":
    main()
