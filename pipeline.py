"""Shared DSP + KNN face recognition pipeline.

Used by main.py (enrollment), marking_attendance.py (live), and the benchmark/
scripts, so the live system and the offline evaluation run exactly the same code.

Two configurations are provided:

* BASELINE  - reproduces the original code exactly (blur on full colour frame,
  detection on the full-resolution frame, per-channel histogram equalisation on
  the colour crop, 50x50x3 = 7,500 raw uint8 features, sklearn KNN k=5 called
  twice per face, threshold 4000, "majority of up to 5" confirmation).
* OPTIMIZED - the pipeline described in the paper, made fast: grayscale first,
  Haar detection on a 0.5x frame, Gaussian low-pass, histogram equalisation,
  resize to 50x50, normalisation to [0,1] (2,500 features), PCA (Eigenfaces),
  one neighbour search per face, N consecutive agreeing frames to confirm.
"""

from __future__ import annotations

import os
import pickle
import queue
import threading
import time
from dataclasses import dataclass, field, asdict, replace
from typing import Callable, Optional

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = os.path.join(BASE_DIR, "data", "haarcascade_frontalface_default.xml")
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_PATH = os.path.join(DATA_DIR, "facesData.pkl")
NAMES_PATH = os.path.join(DATA_DIR, "names.pkl")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
BASELINE_DATA_DIR = os.path.join(DATA_DIR, "baseline")

UNKNOWN = "Unknown"


@dataclass(frozen=True)
class Config:
    name: str = "optimized"
    # --- preprocessing ---
    color_features: bool = False      # baseline: per-channel HE on colour crop (7,500 dims)
    blur_full_frame: bool = False     # baseline: GaussianBlur on the full BGR frame before gray
    blur_ksize: int = 3               # Gaussian kernel on the face crop (0 = off)
    equalization: str = "clahe"       # "he" | "clahe" | "none"  (chosen on inner validation)
    normalize: bool = True            # divide by 255 -> [0, 1]
    face_size: int = 50
    # --- detection ---
    detect_scale: float = 0.5         # Haar runs on a frame resized by this factor
    scale_factor: float = 1.2
    min_neighbors: int = 6
    min_size: int = 80                # minimum face size in full-resolution pixels
    largest_face_only: bool = True    # recognise only the largest face (kiosk use)
    roi_tracking: bool = True         # search around the last box before a full search
    # --- classifier ---
    use_pca: bool = True
    pca_variance: float = 0.95
    k: int = 2                        # K=1 and K=2 tie on inner validation; 2 matches the paper
    unknown_threshold: float = 9.52   # mean distance to k neighbours; chosen on the LFW validation split (results/thresholds.json)
    single_search: bool = True        # one neighbour search per face (baseline: kneighbors + predict)
    # --- temporal confirmation ---
    confirm_rule: str = "consecutive"  # "consecutive" | "baseline_majority"
    confirm_frames: int = 5
    no_face_reset_frames: int = 20

    def to_dict(self):
        return asdict(self)


BASELINE = Config(
    name="baseline",
    color_features=True,
    blur_full_frame=True,
    blur_ksize=0,
    equalization="he",
    normalize=False,
    detect_scale=1.0,
    scale_factor=1.2,
    min_neighbors=8,
    min_size=80,
    largest_face_only=False,
    roi_tracking=False,
    use_pca=False,
    k=5,
    unknown_threshold=4000.0,
    single_search=False,
    confirm_rule="baseline_majority",
    confirm_frames=5,
)

OPTIMIZED = Config()


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
class FaceDetector:
    def __init__(self, cfg: Config, cascade_path: str = CASCADE_PATH):
        self.cfg = cfg
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
        self.last_box = None  # (x, y, w, h) full-res, for ROI tracking

    def to_gray(self, frame):
        """Returns the gray image used for detection (and, for OPTIMIZED, for features)."""
        if self.cfg.blur_full_frame:
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def _detect(self, img, min_size):
        boxes = self.cascade.detectMultiScale(
            img,
            scaleFactor=self.cfg.scale_factor,
            minNeighbors=self.cfg.min_neighbors,
            minSize=(min_size, min_size),
        )
        return [tuple(int(v) for v in b) for b in boxes] if len(boxes) else []

    def detect(self, gray):
        """Returns a list of (x, y, w, h) boxes in full-resolution coordinates."""
        s = self.cfg.detect_scale
        if s != 1.0:
            small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        else:
            small = gray
        min_size = max(20, int(round(self.cfg.min_size * s)))

        boxes = []
        if self.cfg.roi_tracking and self.last_box is not None:
            x, y, w, h = (int(round(v * s)) for v in self.last_box)
            m = w // 2
            x0, y0 = max(0, x - m), max(0, y - m)
            x1, y1 = min(small.shape[1], x + w + m), min(small.shape[0], y + h + m)
            roi = small[y0:y1, x0:x1]
            if roi.shape[0] >= min_size and roi.shape[1] >= min_size:
                boxes = [(bx + x0, by + y0, bw, bh) for (bx, by, bw, bh) in self._detect(roi, min_size)]
        if not boxes:
            boxes = self._detect(small, min_size)

        if s != 1.0:
            inv = 1.0 / s
            boxes = [tuple(int(round(v * inv)) for v in b) for b in boxes]
        if self.cfg.largest_face_only and len(boxes) > 1:
            boxes = [max(boxes, key=lambda b: b[2] * b[3])]
        self.last_box = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
        return boxes


# ----------------------------------------------------------------------------
# Feature extraction (the DSP chain)
# ----------------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _equalize(img, mode):
    if mode == "he":
        return cv2.equalizeHist(img)
    if mode == "clahe":
        return _clahe.apply(img)
    return img


def extract_features(cfg: Config, frame, gray, box):
    """Face crop -> 1-D feature vector, following cfg.

    frame: original BGR frame (used only by the colour baseline)
    gray : grayscale frame from FaceDetector.to_gray (unblurred for OPTIMIZED)
    """
    x, y, w, h = box
    n = cfg.face_size
    if cfg.color_features:
        # Original code: crop from the un-blurred colour frame, equalise each channel.
        crop = frame[y:y + h, x:x + w]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        chans = [_equalize(c, cfg.equalization) for c in cv2.split(crop)]
        face = cv2.resize(cv2.merge(chans), (n, n))
    else:
        # Paper order: gray -> Gaussian low-pass -> histogram equalisation -> resize -> [0,1]
        crop = gray[y:y + h, x:x + w]
        if cfg.blur_ksize:
            crop = cv2.GaussianBlur(crop, (cfg.blur_ksize, cfg.blur_ksize), 0)
        crop = _equalize(crop, cfg.equalization)
        face = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA)
    vec = face.reshape(-1)
    if cfg.normalize:
        return vec.astype(np.float32) * (1.0 / 255.0)
    return vec


def features_from_face_image(cfg: Config, face_img):
    """Feature vector for an image that already *is* a face crop (offline datasets)."""
    h, w = face_img.shape[:2]
    gray = face_img if face_img.ndim == 2 else cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    # (the baseline's full-frame blur only ever influenced detection, never the features)
    return extract_features(cfg, face_img, gray, (0, 0, w, h))


# ----------------------------------------------------------------------------
# Classifier
# ----------------------------------------------------------------------------
class Recognizer:
    """PCA (optional) + distance-weighted KNN with mean-distance unknown rejection.

    The optimised path does ONE neighbour search per face (numpy, brute force) and
    derives both the label and the rejection distance from it. Voting replicates
    sklearn's weights='distance' rule (ties -> first class in sorted order).
    The baseline path uses sklearn exactly as the original code (kneighbors + predict).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.threshold = cfg.unknown_threshold
        self.pca_mean = None
        self.pca_components = None
        self.n_components = None
        self.explained_variance = None

    # ---- training ----
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if self.cfg.single_search:
            X = X.astype(np.float32)
            if self.cfg.use_pca:
                from sklearn.decomposition import PCA
                n_max = min(X.shape[0] - 1, X.shape[1])
                if 0 < self.cfg.pca_variance < 1:
                    pca = PCA(n_components=self.cfg.pca_variance, svd_solver="full").fit(X)
                else:
                    pca = PCA(n_components=min(int(self.cfg.pca_variance), n_max)).fit(X)
                self.pca_mean = pca.mean_.astype(np.float32)
                self.pca_components = pca.components_.astype(np.float32)
                self.n_components = int(pca.n_components_)
                self.explained_variance = float(pca.explained_variance_ratio_.sum())
            Z = self.project(X)
            self.Z = np.ascontiguousarray(Z, dtype=np.float32)
            self.Z_sq = (self.Z * self.Z).sum(axis=1)
            self.classes, self.y_idx = np.unique(y, return_inverse=True)
        else:
            from sklearn.neighbors import KNeighborsClassifier
            self.knn = KNeighborsClassifier(n_neighbors=self.cfg.k, metric="euclidean", weights="distance")
            self.knn.fit(X, y)
        return self

    def project(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.pca_components is None:
            return X
        return (X - self.pca_mean) @ self.pca_components.T

    # ---- inference ----
    def neighbours(self, Q):
        """Q: (m, d) already projected. Returns (dist (m,k), idx (m,k))."""
        k = min(self.cfg.k, self.Z.shape[0])
        d2 = (Q * Q).sum(axis=1)[:, None] + self.Z_sq[None, :] - 2.0 * (Q @ self.Z.T)
        np.maximum(d2, 0, out=d2)
        if k < d2.shape[1]:
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(d2.shape[1]), (d2.shape[0], 1))
        dk = np.take_along_axis(d2, idx, axis=1)
        order = np.argsort(dk, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        dist = np.sqrt(np.take_along_axis(dk, order, axis=1))
        return dist, idx

    def _vote(self, dist, idx):
        labels = self.y_idx[idx]
        n_cls = len(self.classes)
        out = np.empty(len(dist), dtype=np.int64)
        for r in range(len(dist)):
            d = dist[r]
            zero = d == 0
            w = zero.astype(np.float64) if zero.any() else 1.0 / d
            out[r] = np.argmax(np.bincount(labels[r], weights=w, minlength=n_cls))
        return out

    def predict_with_distance(self, X):
        """Batch prediction. Returns (labels_without_rejection, mean_neighbour_distance)."""
        X = np.atleast_2d(X)
        if self.cfg.single_search:
            dist, idx = self.neighbours(self.project(X))
            labels = self.classes[self._vote(dist, idx)]
            return labels, dist.mean(axis=1)
        # baseline: two neighbour searches, as in the original code
        dist, _ = self.knn.kneighbors(X)
        labels = self.knn.predict(X)
        return labels, dist.mean(axis=1)

    def predict_one(self, x):
        """Live path. Returns (label or UNKNOWN, mean distance)."""
        x = np.asarray(x).reshape(1, -1)
        if self.cfg.single_search:
            dist, idx = self.neighbours(self.project(x))
            avg = float(dist[0].mean())
            if avg > self.threshold:
                return UNKNOWN, avg
            return str(self.classes[self._vote(dist, idx)[0]]), avg
        # baseline: exactly the original sequence (predict only when not unknown)
        distances, _ = self.knn.kneighbors(x)
        avg = float(np.mean(distances[0]))
        if avg > self.threshold:
            return UNKNOWN, avg
        return str(self.knn.predict(x)[0]), avg


# ----------------------------------------------------------------------------
# Temporal confirmation
# ----------------------------------------------------------------------------
class Confirmer:
    """consecutive: identity is confirmed after N consecutive frames with the same
    known label (an Unknown or a different label restarts the count).
    baseline_majority: the original rule (majority of a buffer of up to N labels;
    with an empty buffer this confirms on the very first frame)."""

    def __init__(self, cfg: Config):
        self.rule = cfg.confirm_rule
        self.n = cfg.confirm_frames
        self.reset()

    def reset(self):
        self.buffer = []
        self.streak_label = None
        self.streak = 0

    def update(self, label):
        """Returns the currently displayed label and whether it counts as confirmed."""
        if self.rule == "baseline_majority":
            self.buffer.append(label)
            if len(self.buffer) > self.n:
                self.buffer.pop(0)
            final = max(set(self.buffer), key=self.buffer.count)
            return final, final != UNKNOWN
        if label == self.streak_label:
            self.streak += 1
        else:
            self.streak_label, self.streak = label, 1
        confirmed = label != UNKNOWN and self.streak >= self.n
        return label, confirmed


# ----------------------------------------------------------------------------
# Per-frame tracker shared by the live app, live benchmark and simulated stream
# ----------------------------------------------------------------------------
@dataclass
class FrameResult:
    boxes: list
    label: str
    distance: float
    state: str                 # "waiting" | "recognizing" | "recognized"
    elapsed: float             # seconds since first detection (frozen once recognized)
    just_confirmed: bool
    t_recog: Optional[float]   # set on the frame that confirms
    stage_ms: dict = field(default_factory=dict)
    raw_label: Optional[str] = None  # classifier output before temporal confirmation


class RecognitionTracker:
    """Runs detect -> features -> classify -> confirm on one frame and keeps the
    recognition-latency state.

    T_recog = clock() at the moment identity is confirmed
              - capture timestamp of the first frame in which a face was detected.
    """

    def __init__(self, cfg: Config, recognizer: Recognizer, clock: Callable[[], float] = time.perf_counter):
        self.cfg = cfg
        self.detector = FaceDetector(cfg)
        self.recognizer = recognizer
        self.confirmer = Confirmer(cfg)
        self.clock = clock
        self.reset()

    def reset(self):
        self.first_ts = None
        self.confirmed_label = None
        self.frozen = 0.0
        self.no_face = 0
        self.confirmer.reset()
        self.mismatch = 0

    def process(self, frame, capture_ts):
        pc = time.perf_counter
        t0 = pc()
        gray = self.detector.to_gray(frame)
        t1 = pc()
        boxes = self.detector.detect(gray)
        t2 = pc()
        stage = {"gray_ms": (t1 - t0) * 1e3, "detect_ms": (t2 - t1) * 1e3,
                 "features_ms": 0.0, "classify_ms": 0.0}

        label, dist, just, t_recog, raw_label = UNKNOWN, float("nan"), False, None, None
        if not boxes:
            self.no_face += 1
            if self.first_ts is not None and self.no_face >= self.cfg.no_face_reset_frames:
                self.reset()
        else:
            self.no_face = 0
            if self.first_ts is None:
                self.first_ts = capture_ts
            for box in boxes:
                ta = pc()
                vec = extract_features(self.cfg, frame, gray, box)
                tb = pc()
                raw_label, dist = self.recognizer.predict_one(vec)
                tc = pc()
                stage["features_ms"] += (tb - ta) * 1e3
                stage["classify_ms"] += (tc - tb) * 1e3
                label, confirmed = self.confirmer.update(raw_label)
                if self.confirmed_label is None:
                    if confirmed:
                        self.confirmed_label = label
                        t_recog = self.clock() - self.first_ts
                        self.frozen = t_recog
                        just = True
                elif self.cfg.confirm_rule == "consecutive":
                    # hold the confirmed identity; drop it only after N disagreeing frames
                    if raw_label == self.confirmed_label:
                        self.mismatch = 0
                    else:
                        self.mismatch += 1
                        if self.mismatch >= self.cfg.confirm_frames:
                            self.reset()
                            self.first_ts = capture_ts
                if self.confirmed_label is not None and self.cfg.confirm_rule == "consecutive":
                    label = self.confirmed_label
        stage["total_ms"] = (pc() - t0) * 1e3

        if self.confirmed_label is not None:
            state, elapsed = "recognized", self.frozen
        elif self.first_ts is not None:
            state, elapsed = "recognizing", self.clock() - self.first_ts
        else:
            state, elapsed = "waiting", 0.0
        return FrameResult(boxes, label, dist, state, elapsed, just, t_recog, stage, raw_label)


# ----------------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------------
def load_training_data(faces_path=None, names_path=None):
    faces_path, names_path = faces_path or FACES_PATH, names_path or NAMES_PATH
    with open(names_path, "rb") as f:
        names = pickle.load(f)
    with open(faces_path, "rb") as f:
        faces = pickle.load(f)
    return np.asarray(faces), list(names)


def append_training_data(new_faces, name, faces_path=None, names_path=None):
    faces_path, names_path = faces_path or FACES_PATH, names_path or NAMES_PATH
    os.makedirs(os.path.dirname(faces_path), exist_ok=True)
    new_faces = np.asarray(new_faces)
    if os.path.isfile(faces_path) and os.path.isfile(names_path):
        faces, names = load_training_data(faces_path, names_path)
        if faces.shape[1] != new_faces.shape[1]:
            raise RuntimeError(
                f"{faces_path} holds {faces.shape[1]}-dim features but new samples have "
                f"{new_faces.shape[1]}. Run `python migrate_data.py` first.")
        faces = np.append(faces, new_faces.astype(faces.dtype), axis=0)
    else:
        faces, names = new_faces, []
    names = names + [name] * len(new_faces)
    with open(names_path, "wb") as f:
        pickle.dump(names, f)
    with open(faces_path, "wb") as f:
        pickle.dump(faces, f)
    return len(names)


def train_and_save_model(cfg: Config = OPTIMIZED, model_path=None):
    model_path = model_path or MODEL_PATH
    X, y = load_training_data()
    rec = Recognizer(cfg).fit(X, y)
    with open(model_path, "wb") as f:
        pickle.dump(rec, f)
    return rec


def load_model(cfg: Config = OPTIMIZED, model_path=None):
    """Loads data/model.pkl; retrains it if it is missing or older than the data."""
    model_path = model_path or MODEL_PATH
    if (os.path.isfile(model_path)
            and os.path.getmtime(model_path) >= os.path.getmtime(FACES_PATH)):
        with open(model_path, "rb") as f:
            rec = pickle.load(f)
        if rec.cfg == cfg:
            return rec
    return train_and_save_model(cfg, model_path)


# ----------------------------------------------------------------------------
# Non-blocking text-to-speech
# ----------------------------------------------------------------------------
class Speaker:
    """pyttsx3 runs in one background thread, initialised once; say() never blocks."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
        except Exception as e:  # no audio device etc.
            print(f"[tts disabled] {e}")
            engine = None
        while True:
            text = self.q.get()
            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[tts error] {e}")

    def say(self, text):
        self.q.put(text)
