# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CPU-only face recognition attendance system (NED University DSP course project, subject of a research paper). Pipeline: Haar cascade detection → DSP preprocessing → PCA + KNN classifier. The DSP preprocessing story (grayscale, Gaussian filtering, histogram equalisation, normalisation, resize, flatten) is the core of the paper, so keep it central and don't swap in deep learning models, GPU code or new frameworks.

`CLAUDE_CODE_PROMPT.md` was the latency/benchmark task. Its results are in `REPORT.md`, and every code change is listed in `CHANGES.md`. The honesty rules there still apply: every reported number must come from a script output in `results/`.

## Commands

Run everything from the repo root. Dependencies are pinned in `requirements.txt`; OpenCV must be 4.x, because 5.0 removed `cv2.CascadeClassifier`. A local venv lives in `.venv/` (git-ignored).

```bash
pip install -r requirements.txt
python main.py [--name NAME]            # enroll (webcam, 100 samples) -> data/*.pkl + data/model.pkl
python marking_attendance.py            # live; W = mark, Q = quit; --timing-csv, --threshold, --confirm-frames
streamlit run webapp.py                 # dashboard for today's CSV
python migrate_data.py                  # one-time: old 7,500-dim data -> new format (old copied to data/baseline/)
python baseline/marking_attendance.py   # the original code, unchanged except data paths (data/baseline/)

python tests/test_pipeline.py           # unit tests (also pytest-compatible: python -m pytest tests)
python tests/test_integration.py        # migration / model / CSV format / tracker, uses ORL
python benchmark/run_all.py             # full offline evaluation (~1 h), writes results/
python benchmark/eval_latency.py --dataset lfw --steps 0,8   # one part of the latency ladder
python benchmark/live_latency.py --trials 20 [--baseline]    # webcam trials (or --video FILE --data-dir DIR)
```

Datasets download to `datasets/` (git-ignored). Run latency benchmarks on an otherwise idle machine; they measure wall-clock time.

## Architecture

- **`pipeline.py` is the single source of truth.** Enrollment, the live app and every benchmark import it, so a feature change affects stored data. Stored features in `data/facesData.pkl` must match `OPTIMIZED`: 2,500 float32 values in [0,1]. `load_model` retrains `data/model.pkl` when the data is newer or the config differs.
  - **`Config` dataclass** with two instances: `BASELINE` reproduces the original code exactly; `OPTIMIZED` is the final pipeline. The benchmark ladder (`benchmark/eval_latency.py`) derives intermediate steps with `dataclasses.replace`.
  - **Features (`extract_features`):** gray → Gaussian 3x3 on the face crop → CLAHE → resize 50x50 (INTER_AREA) → /255.
  - **Detection (`FaceDetector`):** Haar on a 0.5x frame, minNeighbors 6, ROI search around the last box first, largest face only.
  - **Classifier (`Recognizer`):** PCA (95% variance, fitted on enrollment only), then one numpy brute-force neighbour search giving both the distance-weighted vote (bit-identical to sklearn, unit-tested) and the mean distance for unknown rejection (threshold 9.52 in PCA space). The baseline path calls sklearn twice, like the original.
  - **Confirmation (`Confirmer`):** N = 5 consecutive identical known labels. `baseline_majority` reproduces the original bug, where it confirms on the first frame.
  - **`RecognitionTracker.process(frame, capture_ts)`:** per-frame state machine and stage timing. T_recog = confirm time − capture time of the first frame with a detected face; the on-screen timer shows exactly this. It takes a `clock` callable, so the benchmark can drive it with a virtual 30 fps clock.
  - **`Speaker`:** non-blocking pyttsx3 in a background thread.
- **`display.py`:** drawing (`render`, and `render_baseline` for timing comparison). The feed goes into `image.png` at `[100:580, 110:750]`.
- **`main.py`:** writes each sample in both formats (`data/` and `data/baseline/`) from the same detected box, so baseline and optimized can be compared on one enrollment.
- **`benchmark/common.py`:** dataset loading (ORL, LFW capped at 50 per person), seeded splits, and synthetic 640x480 frames: `embed()` places a face image on a fixed background with optional jitter. `eval_accuracy.py` caches features per preprocessing key; `FEATURE_FIELDS` must list every Config field that affects features.
- **`webapp.py`** reads only today's `Attendance/Attendance_DD-MM-YYYY.csv` and depends on the header `Name of Student`. Keep the CSV format (`Name of Student`, `Time when attendance marked`, time as `HH-MM-SS`) unchanged, and don't redesign the UI.
