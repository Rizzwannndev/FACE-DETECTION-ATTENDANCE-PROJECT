# CHANGES

One entry per change, in the order made. Unless stated otherwise, "LFW stream" numbers come from `results/latency_ladder.csv` and "ORL stream" numbers from `results/latency_ladder_orl.csv`. Each ladder step adds one change to the previous step. T_frame is the mean over frames with a face. Machine: i5-3470, see REPORT.md.

## 1. Original code kept as baseline
- What: the original `main.py` and `marking_attendance.py` were copied to `baseline/`, with data in `data/baseline/`. `pipeline.BASELINE` reproduces them exactly for benchmarking.
- Why: every improvement is measured against the old code on the same machine and data.
- Files: baseline/*, pipeline.py

## 2. Shared pipeline module and stage timing harness
- What: preprocessing, detection, classification and confirmation now live in one place (`pipeline.py`), used by enrollment, the live app and all benchmarks. Every frame records gray, detect, features, classify and total time; `--timing-csv` writes them to a CSV.
- Why: the preprocessing was duplicated in two scripts, and nothing was measured.
- Files: pipeline.py, marking_attendance.py, main.py

## 3. Timer measures true recognition latency
- What: T_recog = confirmation time − capture timestamp of the first frame in which a face was detected. The old timer started at program start or reset, so it included camera warm-up and the time before the person stepped in.
- Why: the old 0.50–0.60 s reading did not measure recognition.
- Files: pipeline.py (RecognitionTracker), display.py

## 4. One neighbour search per face (numpy)
- What: a single brute-force search gives both the label (distance-weighted vote, identical to sklearn; unit-tested) and the rejection distance. It replaces `kneighbors()` + `predict()`.
- Effect: classify 46.6 → 2.6 ms, T_frame 55.4 → 10.8 ms (LFW stream, 749 enrolled 7,500-dim samples).
- Files: pipeline.py

## 5. Paper's DSP chain: gray first, Gaussian, HE, [0,1], 2,500-dim
- What: gray → 3x3 Gaussian (on the face crop) → histogram equalisation → resize 50x50 → /255. In the old code the blur only reached the detector, never the features, and features were 7,500-dim raw colour.
- Effect: classify 2.6 → 0.97 ms, gray conversion 0.36 → 0.15 ms, T_frame 10.8 → 8.8 ms. The unknown threshold was re-tuned on validation (12.02).
- Files: pipeline.py

## 6. Haar detection on a 0.5x frame, minNeighbors 6
- What: detection runs on a 320x240 INTER_AREA-downscaled frame with minSize 40; boxes are scaled back.
- Effect: on frames with a face there is no real gain (7.4 → 7.3 ms), because with minSize 80 OpenCV already skipped the small scales. Empty frames: 4.40 → 3.28 ms. Detection rate 96.3% → 97.3% with no false positives on empty frames (`detector_settings.csv`). Kept for the detection rate.
- Files: pipeline.py

## 7. PCA (Eigenfaces) before KNN
- What: PCA keeping 95% of variance, fitted on enrollment data only and saved in `data/model.pkl`.
- Effect: classify 0.79 → 0.51 ms. Accuracy: ORL 89.0% (no PCA) vs 88.0%, LFW 27.0% vs 27.2% (`ablation.csv`).
- Files: pipeline.py, main.py

## 8. Recognise only the largest face
- What: one face per frame (kiosk use); the old code ran every detected box through one shared vote buffer.
- Effect: T_frame 8.45 → 8.01 ms (LFW).
- Files: pipeline.py

## 9. ROI search around the last face box
- What: search an area 2x the size of the last box first, and fall back to a full-frame search when nothing is found there.
- Effect: detect 7.2 → 4.0 ms, T_frame 8.0 → 4.8 ms (LFW); T_frame 9.4 → 6.1 ms (ORL). Correct-confirmation rate unchanged (15.8% → 15.8% LFW, 28.9% → 30.0% ORL).
- Files: pipeline.py

## 10. CLAHE and K = 2, chosen on inner validation
- What: chosen on an inner split of the training data only (`param_selection.csv`). CLAHE beat HE, and K=1 and K=2 tied (with distance weights they always give the same label). K=2 matches the paper.
- Effect (test split): ORL rank-1 accuracy 83.5% (K=5) → 88.0%; HE vs CLAHE: 85.0% → 88.0%. On LFW, HE is slightly better on the test split (28.4% vs 27.2%); reported as is.
- Files: pipeline.py, benchmark/select_params.py

## 11. Confirmation really needs N = 5 consecutive frames
- What: identity is confirmed only after 5 consecutive frames agree on the same known person. The old majority rule confirmed on the first frame after every reset (unit test `test_baseline_rule_confirms_on_first_frame`).
- Effect (ORL stream): wrong-identity confirmations 1.1% → 0% and accepted impostors 2.5% → 0%, at the cost of latency (median 7.7 → 139.7 ms). N=5 is the smallest N with zero errors in `confirm_n_sweep_orl.csv`.
- Files: pipeline.py

## 12. Unknown threshold re-tuned for the new feature space
- What: 4000 (raw-pixel units) → 9.52 (PCA space of [0,1] features). It is the threshold that minimises (FAR+FRR)/2 on the LFW validation split (`thresholds.json`). Override with `--threshold`.
- Files: pipeline.py

## 13. Cheaper drawing
- What: only the label strip is darkened (not a full-frame copy + addWeighted), and the frame is not resized when it is already 640x480.
- Effect: 1.53 → 0.28 ms mean per frame (`render_timing.csv`).
- Files: display.py

## 14. Non-blocking voice feedback
- What: pyttsx3 is initialised once in a background thread fed by a queue; `say()` returns immediately. Not timed: the main loop no longer waits on speech by construction.
- Files: pipeline.py (Speaker), marking_attendance.py

## 15. In-session duplicate prevention; Attendance/ auto-created
- What: a set of names already marked in this session ("X is already marked"); the `Attendance/` folder is created if missing. CSV format unchanged (checked by `tests/test_integration.py` against the columns `webapp.py` reads).
- Files: marking_attendance.py

## 16. Enrollment stores both formats; one-time migration
- What: `main.py` stores new 2,500-dim features in `data/` and original 7,500-dim features in `data/baseline/` from the same capture, then retrains `data/model.pkl`. `migrate_data.py` converts an old `facesData.pkl` (approximately; re-enrolling is better).
- Files: main.py, migrate_data.py

## 17. Camera settings and fps display
- What: requests 640x480 at 30 fps with buffer size 1. Real fps is shown on screen and logged by `benchmark/live_latency.py`.
- Files: marking_attendance.py, display.py

## 18. Pinned dependencies
- What: `requirements.txt` pins the versions used. OpenCV must be 4.x, because 5.0 removed `cv2.CascadeClassifier`.
- Files: requirements.txt

## 19. Benchmarks and tests
- What: `benchmark/run_all.py` (ORL + LFW accuracy, open set, ablation, PCA curve, detector settings, simulated-stream latency ladder, N sweep, plots), `benchmark/live_latency.py` (webcam trials), and unit + integration tests in `tests/`.
- Files: benchmark/*, tests/*
