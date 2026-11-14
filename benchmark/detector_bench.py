"""Haar detector settings: time per frame, detection rate, false positives.

Frames: LFW images embedded in 640x480 frames (one per image; the first 600
images of the capped LFW set), plus 200 jittered empty-background frames.
A detection counts as a hit when its centre lies inside the known LFW face
region; any other box is counted as a false positive.

Output: results/detector_settings.csv
"""

import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import common as C
import pipeline as P
import eval_accuracy as A

N_FACES = 600
N_EMPTY = 200

SETTINGS = [
    ("baseline: full-res, blur, sf1.2, mn8, min80", P.BASELINE),
    ("full-res, no blur, mn8", replace(P.BASELINE, blur_full_frame=False)),
    ("0.5x, mn8", replace(P.BASELINE, blur_full_frame=False, detect_scale=0.5)),
    ("0.5x, mn6 (optimized)", replace(P.OPTIMIZED, roi_tracking=False)),
    ("0.5x, mn4", replace(P.OPTIMIZED, min_neighbors=4)),
    ("0.5x, mn6, sf1.3", replace(P.OPTIMIZED, scale_factor=1.3)),
    ("0.5x, mn6, min100", replace(P.OPTIMIZED, min_size=100)),
    ("0.25x, mn6", replace(P.OPTIMIZED, detect_scale=0.25)),
]


def main():
    imgs, _, _ = A.dataset("lfw")
    rng = np.random.default_rng(C.SEED)
    faces = [C.embed(im) for im in imgs[:N_FACES]]
    empty = []
    for _ in range(N_EMPTY):
        bg = C.background().astype(np.float32) * rng.uniform(0.9, 1.1) + rng.normal(0, 2, (C.FRAME_H, C.FRAME_W, 3))
        empty.append(np.clip(bg, 0, 255).astype(np.uint8))
    rows = []
    for label, cfg in SETTINGS:
        det = P.FaceDetector(replace(cfg, largest_face_only=False, roi_tracking=False))
        det.detect(det.to_gray(faces[0][0]))  # warm-up
        t_face, hits, fp = [], 0, 0
        for frame, (bx, by, bw, bh) in faces:
            t = time.perf_counter()
            boxes = det.detect(det.to_gray(frame))
            t_face.append((time.perf_counter() - t) * 1e3)
            inside = [b for b in boxes if bx <= b[0] + b[2] / 2 <= bx + bw and by <= b[1] + b[3] / 2 <= by + bh]
            hits += bool(inside)
            fp += len(boxes) - len(inside)
        t_empty, fp_empty = [], 0
        for frame in empty:
            t = time.perf_counter()
            boxes = det.detect(det.to_gray(frame))
            t_empty.append((time.perf_counter() - t) * 1e3)
            fp_empty += len(boxes)
        s = C.summarize(t_face)
        rows.append({"setting": label, "detect_ms_mean": s["mean"], "detect_ms_median": s["median"],
                     "detect_ms_p95": s["p95"], "empty_frame_ms_mean": float(np.mean(t_empty)),
                     "detection_rate": hits / len(faces), "false_pos_per_face_frame": fp / len(faces),
                     "false_pos_per_empty_frame": fp_empty / len(empty)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS, "detector_settings.csv"), index=False)


if __name__ == "__main__":
    main()
