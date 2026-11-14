"""One-time migration of enrollment data from the original format.

Old format: data/facesData.pkl = N x 7,500 uint8 (50x50 BGR, per-channel equalised).
New format: data/facesData.pkl = N x 2,500 float32 (50x50 gray, Gaussian, HE, [0,1]).

The old files are moved to data/baseline/ (where baseline/*.py read them) and
new features are derived from them. The derivation is approximate: the old
samples were equalised per colour channel and resized before we see them, so
gray conversion + blur + HE is applied to the 50x50 colour sample instead of the
full-resolution crop. For best accuracy, re-enroll everyone with main.py.

Usage: python migrate_data.py
"""

import os
import pickle
import shutil

import cv2
import numpy as np

import pipeline as P


def convert(old):
    cfg = P.OPTIMIZED
    out = []
    for row in np.asarray(old, np.uint8):
        bgr = row.reshape(50, 50, 3)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out.append(P.extract_features(cfg, bgr, gray, (0, 0, 50, 50)))
    return np.asarray(out, np.float32)


def main():
    X, names = P.load_training_data()
    if X.shape[1] == P.OPTIMIZED.face_size ** 2:
        print("data/facesData.pkl is already in the new format. Nothing to do.")
        return
    if X.shape[1] != 7500:
        raise SystemExit(f"Unexpected feature size {X.shape[1]}.")
    os.makedirs(P.BASELINE_DATA_DIR, exist_ok=True)
    for f in ("facesData.pkl", "names.pkl"):
        dst = os.path.join(P.BASELINE_DATA_DIR, f)
        if os.path.exists(dst):
            raise SystemExit(f"{dst} already exists; refusing to overwrite it.")
        shutil.copy2(os.path.join(P.DATA_DIR, f), dst)
    new = convert(X)
    with open(P.FACES_PATH, "wb") as f:
        pickle.dump(new, f)
    with open(P.NAMES_PATH, "wb") as f:
        pickle.dump(list(names), f)
    rec = P.train_and_save_model(P.OPTIMIZED)
    print(f"Migrated {len(new)} samples of {len(set(names))} people. Old files copied to data/baseline/. "
          f"PCA {rec.n_components} components.")


if __name__ == "__main__":
    main()
