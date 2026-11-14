"""Dataset loading, splits and frame synthesis shared by the benchmark scripts.

All randomness goes through numpy Generators created from SEED, so every run of
benchmark/run_all.py produces the same splits and the same synthetic frames.
"""

import os
import platform
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pipeline as P  # noqa: E402

DATA_HOME = os.path.join(ROOT, "datasets")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 42
FRAME_W, FRAME_H = 640, 480
LFW_MAX_PER_ID = 50          # cap to limit the George W. Bush / Colin Powell imbalance
LFW_MIN_PER_ID = 20
LFW_SCALE = 1.6              # 250x250 LFW image -> 400x400 inside a 640x480 frame
# sklearn's default LFW face slice (rows 70:195, cols 78:172), used as fallback crop
LFW_SLICE = (70, 195, 78, 172)
# ORL stream: 64x64 crop padded by 16 px (replicated border) so Haar can find it, x3 -> 288x288
ORL_PAD = 16
ORL_SCALE = 3.0
ORL_SLICE = (ORL_PAD, ORL_PAD + 64, ORL_PAD, ORL_PAD + 64)


def orl_base(im):
    """64x64 gray ORL crop -> 96x96 BGR image with margin (for the simulated stream)."""
    p = cv2.copyMakeBorder(im, ORL_PAD, ORL_PAD, ORL_PAD, ORL_PAD, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------
def load_orl():
    """ORL / AT&T (Olivetti): 40 ids x 10 gray 64x64 face crops -> uint8."""
    from sklearn.datasets import fetch_olivetti_faces
    d = fetch_olivetti_faces(data_home=DATA_HOME)
    imgs = (d.images * 255).round().astype(np.uint8)
    return imgs, d.target.astype(int), [f"orl_{i:02d}" for i in range(40)]


def load_lfw(seed=SEED):
    """LFW (funneled), people with >= 20 images, at most 50 random images each.
    Returns full 250x250 BGR uint8 images (face is roughly centred)."""
    from sklearn.datasets import fetch_lfw_people
    d = fetch_lfw_people(data_home=DATA_HOME, min_faces_per_person=LFW_MIN_PER_ID,
                         resize=1.0, slice_=None, color=True)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(d.target):
        idx = np.flatnonzero(d.target == c)
        if len(idx) > LFW_MAX_PER_ID:
            idx = np.sort(rng.choice(idx, LFW_MAX_PER_ID, replace=False))
        keep.extend(idx.tolist())
    keep = np.array(keep)
    imgs = (d.images[keep] * 255).round().astype(np.uint8)[..., ::-1].copy()  # RGB -> BGR
    return imgs, d.target[keep].astype(int), list(d.target_names)


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
def closed_split(y, train_frac, seed=SEED):
    """Per-identity split. Returns (train_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = max(1, int(round(len(idx) * train_frac)))
        tr += idx[:n].tolist()
        te += idx[n:].tolist()
    return np.array(tr), np.array(te)


def open_split(y, unknown_frac, enroll_frac, val_frac, seed=SEED):
    """Identities are split into known / unknown. Known ids are split per identity
    into enroll / val / test; unknown ids are split by identity into val / test
    impostors (never enrolled). Returns dict of index arrays."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(y))
    n_unk = int(round(len(ids) * unknown_frac))
    unk, known = ids[:n_unk], ids[n_unk:]
    half = len(unk) // 2
    out = {"enroll": [], "val_gen": [], "test_gen": [],
           "val_imp": np.flatnonzero(np.isin(y, unk[:half])),
           "test_imp": np.flatnonzero(np.isin(y, unk[half:])),
           "known_ids": np.sort(known), "unknown_ids": np.sort(unk)}
    for c in known:
        idx = rng.permutation(np.flatnonzero(y == c))
        ne = max(1, int(round(len(idx) * enroll_frac)))
        nv = max(1, int(round(len(idx) * val_frac)))
        out["enroll"] += idx[:ne].tolist()
        out["val_gen"] += idx[ne:ne + nv].tolist()
        out["test_gen"] += idx[ne + nv:].tolist()
    for k in ("enroll", "val_gen", "test_gen"):
        out[k] = np.array(out[k])
    return out


# ----------------------------------------------------------------------------
# Frame synthesis (LFW image placed in a 640x480 "webcam" frame)
# ----------------------------------------------------------------------------
_bg_cache = {}


def background(seed=SEED):
    """A deterministic, smooth, textured 640x480 BGR background (no faces)."""
    if seed not in _bg_cache:
        rng = np.random.default_rng(seed)
        noise = rng.integers(0, 256, (FRAME_H // 8, FRAME_W // 8, 3), dtype=np.uint8)
        bg = cv2.resize(noise, (FRAME_W, FRAME_H), interpolation=cv2.INTER_CUBIC)
        bg = cv2.GaussianBlur(bg, (0, 0), 6)
        bg = cv2.addWeighted(bg, 0.5, np.full_like(bg, 120), 0.5, 0)
        _bg_cache[seed] = bg
    return _bg_cache[seed].copy()


def embed(img, rng=None, scale=LFW_SCALE, face_slice=LFW_SLICE):
    """Place a square image (250x250 LFW, or 96x96 padded ORL) into a 640x480 frame.
    rng=None -> centred, no jitter (used for accuracy).
    rng      -> small shift / scale / brightness / noise jitter (used for video simulation).
    Returns (frame, face_box_fallback) where the box is sklearn's LFW face slice
    mapped into frame coordinates."""
    s = scale
    dx = dy = 0
    gain = 1.0
    if rng is not None:
        s = scale * rng.uniform(0.97, 1.03)
        dx, dy = rng.integers(-4, 5, size=2)
        gain = rng.uniform(0.96, 1.04)
    size = int(round(img.shape[0] * s))
    face = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    frame = background()
    x0 = (FRAME_W - size) // 2 + int(dx)
    y0 = (FRAME_H - size) // 2 + int(dy)
    # clip to frame
    fx0, fy0 = max(0, -x0), max(0, -y0)
    X0, Y0 = max(0, x0), max(0, y0)
    w = min(size - fx0, FRAME_W - X0)
    h = min(size - fy0, FRAME_H - Y0)
    frame[Y0:Y0 + h, X0:X0 + w] = face[fy0:fy0 + h, fx0:fx0 + w]
    if rng is not None:
        noisy = frame.astype(np.float32) * gain + rng.normal(0, 2.0, frame.shape)
        frame = np.clip(noisy, 0, 255).astype(np.uint8)
    r0, r1, c0, c1 = face_slice
    box = (x0 + int(c0 * s), y0 + int(r0 * s), int((c1 - c0) * s), int((r1 - r0) * s))
    return frame, box


def lfw_features(cfg, imgs, scale=LFW_SCALE, face_slice=LFW_SLICE):
    """Runs the live detector + feature extraction of `cfg` on each image
    embedded in a 640x480 frame. Falls back to the dataset face box if Haar finds
    nothing. Returns (X, detected_mask)."""
    det = P.FaceDetector(cfg)
    feats, detected = [], []
    for img in imgs:
        frame, fallback = embed(img, scale=scale, face_slice=face_slice)
        gray = det.to_gray(frame)
        det.last_box = None
        boxes = det.detect(gray)
        if boxes:
            # the face we want is the one closest to the centre (LFW can contain background people)
            box = min(boxes, key=lambda b: (b[0] + b[2] / 2 - FRAME_W / 2) ** 2 + (b[1] + b[3] / 2 - FRAME_H / 2) ** 2)
        else:
            box = fallback
        feats.append(P.extract_features(cfg, frame, gray, box))
        detected.append(bool(boxes))
    return np.array(feats), np.array(detected)


def orl_features(cfg, imgs):
    """ORL images are already tight face crops: the whole image is the face box."""
    return np.array([P.features_from_face_image(cfg, im) for im in imgs]), np.ones(len(imgs), bool)


def environment():
    import sklearn
    info = {
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cv2_threads": cv2.getNumThreads(),
    }
    try:
        import subprocess
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                                 capture_output=True, text=True, timeout=30).stdout.split("\n")
            info["cpu"] = out[0].strip()
            info["ram_gb"] = out[1].strip()
        else:
            info["cpu"] = platform.processor()
    except Exception as e:
        info["cpu"] = f"unknown ({e})"
    return info


def summarize(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "p95": np.nan, "min": np.nan, "max": np.nan}
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}
