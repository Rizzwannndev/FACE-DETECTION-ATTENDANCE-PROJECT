"""Integration tests that need no webcam: data migration, enrollment storage,
model training/loading, attendance CSV (format read by webapp.py), and the full
tracker on synthetic frames. Uses ORL images and a temporary data directory.

Run: python -m pytest tests  (or: python tests/test_integration.py)
"""

import os
import pickle
import sys
import tempfile
from dataclasses import replace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmark"))

import pipeline as P  # noqa: E402


def _use_tmp_data(tmp):
    P.DATA_DIR = tmp
    P.FACES_PATH = os.path.join(tmp, "facesData.pkl")
    P.NAMES_PATH = os.path.join(tmp, "names.pkl")
    P.MODEL_PATH = os.path.join(tmp, "model.pkl")
    P.BASELINE_DATA_DIR = os.path.join(tmp, "baseline")


def _orl_frames(person, n=10):
    import common as C
    imgs, y, _ = C.load_orl()
    base = [C.orl_base(im) for im in imgs[y == person][:n]]
    return [C.embed(b, scale=C.ORL_SCALE, face_slice=C.ORL_SLICE)[0] for b in base]


def test_migration_and_model_roundtrip():
    import migrate_data
    with tempfile.TemporaryDirectory() as tmp:
        _use_tmp_data(tmp)
        # old-format enrollment exactly as the original main.py would store it
        old, names = [], []
        det = P.FaceDetector(P.BASELINE)
        for person, name in ((0, "alice"), (1, "bob")):
            for f in _orl_frames(person):
                g = det.to_gray(f)
                boxes = det.detect(g)
                if boxes:
                    old.append(P.extract_features(P.BASELINE, f, g, boxes[0]))
                    names.append(name)
        with open(P.FACES_PATH, "wb") as fh:
            pickle.dump(np.asarray(old), fh)
        with open(P.NAMES_PATH, "wb") as fh:
            pickle.dump(names, fh)
        migrate_data.main()
        X, n2 = P.load_training_data()
        assert X.shape == (len(old), 2500) and X.dtype == np.float32 and n2 == names
        assert 0.0 <= X.min() and X.max() <= 1.0
        Xb, _ = P.load_training_data(os.path.join(tmp, "baseline", "facesData.pkl"),
                                     os.path.join(tmp, "baseline", "names.pkl"))
        assert Xb.shape[1] == 7500
        rec = P.load_model(P.OPTIMIZED)
        assert os.path.isfile(P.MODEL_PATH) and set(rec.classes) == {"alice", "bob"}
        assert P.load_model(P.OPTIMIZED).n_components == rec.n_components  # loads cached file


def test_enrollment_append_and_tracker_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        _use_tmp_data(tmp)
        cfg = P.OPTIMIZED
        det = P.FaceDetector(cfg)
        for person, name in ((0, "alice"), (1, "bob"), (2, "carol")):
            feats = []
            for f in _orl_frames(person, 6):           # enroll on images 0-5
                g = det.to_gray(f)
                for b in det.detect(g):
                    feats.append(P.extract_features(cfg, f, g, b))
            P.append_training_data(np.asarray(feats, np.float32), name)
        rec = P.train_and_save_model(cfg)
        # unseen image of alice, repeated with jitter, as a 30 fps stream
        import common as C
        imgs, y, _ = C.load_orl()
        probe = C.orl_base(imgs[y == 0][8])
        rng = np.random.default_rng(0)
        rec.threshold = 1e9  # identity test only
        tr = P.RecognitionTracker(cfg, rec, clock=lambda: t["now"])
        t = {"now": 0.0}
        res = None
        for i in range(15):
            t["now"] = i / 30 + 0.005
            frame = C.embed(probe, rng, scale=C.ORL_SCALE, face_slice=C.ORL_SLICE)[0]
            res = tr.process(frame, i / 30)
            if res.just_confirmed:
                break
        assert res.just_confirmed and res.label == "alice", (res.label, res.state)
        assert res.t_recog >= (cfg.confirm_frames - 1) / 30


def test_attendance_csv_format_matches_webapp():
    import pandas as pd
    import marking_attendance as M
    with tempfile.TemporaryDirectory() as tmp:
        M.ATTENDANCE_DIR = os.path.join(tmp, "Attendance")   # created on demand
        path = M.mark("alice")
        M.mark("bob")
        df = pd.read_csv(path)
        assert list(df.columns) == ["Name of Student", "Time when attendance marked"]
        assert list(df["Name of Student"]) == ["alice", "bob"]
        assert len(df.iloc[0, 1].split("-")) == 3   # HH-MM-SS
        assert os.path.basename(path).startswith("Attendance_") and path.endswith(".csv")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
