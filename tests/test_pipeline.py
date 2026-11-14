"""Unit tests. Run: python -m pytest tests  (or: python tests/test_pipeline.py)"""

import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pipeline as P  # noqa: E402


def _data(seed=0, n_cls=6, per=12, d=60):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (n_cls, d))
    X = np.concatenate([c + rng.normal(0, 0.6, (per, d)) for c in centers]).astype(np.float32)
    y = np.repeat([f"p{i}" for i in range(n_cls)], per)
    return X, y


def test_single_search_matches_sklearn():
    from sklearn.neighbors import KNeighborsClassifier
    X, y = _data()
    Xq, _ = _data(seed=1)
    for k in (1, 2, 3, 5):
        cfg = replace(P.OPTIMIZED, use_pca=False, k=k)
        rec = P.Recognizer(cfg).fit(X, y)
        lab, dist = rec.predict_with_distance(Xq)
        sk = KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="distance").fit(X, y)
        d_sk, _ = sk.kneighbors(Xq)
        assert (lab == sk.predict(Xq)).all(), k
        assert np.allclose(dist, d_sk.mean(axis=1), atol=1e-3), k


def test_k1_equals_k2_labels():
    X, y = _data()
    Xq, _ = _data(seed=3)
    l1, _ = P.Recognizer(replace(P.OPTIMIZED, use_pca=False, k=1)).fit(X, y).predict_with_distance(Xq)
    l2, _ = P.Recognizer(replace(P.OPTIMIZED, use_pca=False, k=2)).fit(X, y).predict_with_distance(Xq)
    assert (l1 == l2).all()


def test_predict_one_rejects_far_samples():
    X, y = _data()
    rec = P.Recognizer(replace(P.OPTIMIZED, use_pca=True, unknown_threshold=1.0)).fit(X, y)
    label, d = rec.predict_one(X[0] + 100)
    assert label == P.UNKNOWN and d > 1.0
    rec.threshold = 1e9
    assert rec.predict_one(X[0])[0] == y[0]


def test_consecutive_confirmation_needs_n_frames():
    c = P.Confirmer(replace(P.OPTIMIZED, confirm_frames=5))
    seq = ["a", "a", "a", "a"]
    assert not any(c.update(s)[1] for s in seq)
    assert c.update("a")[1]                       # 5th agreeing frame
    c.reset()
    for s in ["a", "a", "b", "a", "a", "a", "a"]:
        ok = c.update(s)[1]
    assert not ok                                  # streak restarted by "b": only 4 a's since
    assert c.update("a")[1]
    c.reset()
    assert not any(c.update(P.UNKNOWN)[1] for _ in range(10))


def test_baseline_rule_confirms_on_first_frame():
    """Documents the original bug: an empty buffer confirms after ONE frame."""
    c = P.Confirmer(P.BASELINE)
    assert c.update("a") == ("a", True)


def test_tracker_latency_definition():
    """T_recog is measured from the first detected frame's capture time."""
    class FakeDet:
        last_box = None
        def to_gray(self, f): return f
        def detect(self, g): return [(0, 0, 10, 10)] if g.mean() > 0 else []

    class FakeRec:
        def predict_one(self, v): return "alice", 0.1

    now = {"t": 0.0}
    cfg = replace(P.OPTIMIZED, confirm_frames=3, blur_ksize=0)
    tr = P.RecognitionTracker.__new__(P.RecognitionTracker)
    tr.cfg, tr.detector, tr.recognizer, tr.confirmer, tr.clock = cfg, FakeDet(), FakeRec(), P.Confirmer(cfg), lambda: now["t"]
    tr.reset()
    empty, face = np.zeros((20, 20), np.uint8), np.full((20, 20), 9, np.uint8)
    for i in range(3):                       # 3 empty frames at 0, 1/30, 2/30
        now["t"] = i / 30 + 0.01
        assert tr.process(empty, i / 30).state == "waiting"
    res = None
    for i in range(3, 6):                    # face from frame 3 (t=0.1)
        now["t"] = i / 30 + 0.01
        res = tr.process(face, i / 30)
    assert res.just_confirmed and res.label == "alice"
    assert abs(res.t_recog - (2 / 30 + 0.01)) < 1e-9   # (N-1) frame periods + processing


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
