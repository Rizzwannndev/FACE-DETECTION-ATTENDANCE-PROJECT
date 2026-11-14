# Recognition latency and accuracy: baseline vs optimized pipeline

Every number below comes from a CSV in `results/`, produced by `python benchmark/run_all.py`, except the ORL stream ladder and LFW ladder steps 7–8, which come from `python benchmark/eval_latency.py --dataset lfw --steps 7,8` and `--dataset orl --genuine 90 --impostor 40`. Seed 42 throughout.

## Summary

**Is the 0.15–0.20 s target met? Partly, and only on simulated streams. No live webcam measurement exists yet.**

| End-to-end latency T_recog, final pipeline (N = 5) | median | mean | p95 |
|---|---|---|---|
| ORL stream (controlled faces), 45 genuine confirmations | **0.140 s** | **0.198 s** | 0.590 s |
| LFW stream (unconstrained faces), 61 genuine confirmations | **0.171 s** | 0.348 s | 0.972 s |

- **Median:** within the target on LFW. On ORL it is 10 ms *below* the range, sitting at the theoretical floor for N = 5 at 30 fps: 4 × 33.3 ms + T_frame ≈ 138 ms.
- **Mean:** within the target on ORL, not on LFW.
- **p95:** not within the target on either stream. The slow trials are ones where the classifier changes its answer between frames, which restarts the 5-frame count. Processing speed is not what limits them (see Latency results).
- **Live webcam:** the test machine has no camera, so no live number exists. `benchmark/live_latency.py` was tested on a synthetic video file (2 of 3 trials confirmed, both in 0.139–0.141 s). The live numbers must be filled in from the owner's run (see "How to fill in the live numbers").

**Per-frame processing T_frame** (frames with a face, 640x480):

| Stream | Baseline mean / median / p95 | Optimized mean / median / p95 |
|---|---|---|
| LFW | 55.4 / 54.8 / 92.7 ms | **4.9 / 4.8 / 6.8 ms** (11x faster) |
| ORL | 16.3 / 14.3 / 21.2 ms | **6.1 / 5.7 / 9.0 ms** |

The baseline is slow on LFW because its KNN cost grows with the number of enrolled samples (749 × 7,500-dim, searched twice per face). On the LFW stream the baseline could only process 19.9 fps, so it dropped frames. The optimized pipeline processed every frame (30.5 fps).

**Accuracy** (closed-set rank-1 on the test split; open set at the threshold chosen on validation):

| | ORL baseline | ORL optimized | LFW baseline | LFW optimized |
|---|---|---|---|---|
| Rank-1 accuracy | 80.0% | **88.0%** | **30.2%** | 27.2% |
| Macro F1 | 0.792 | **0.881** | **0.279** | 0.271 |
| Open set FAR / FRR | 50.0% / 32.2% | **10.0% / 24.4%** | 57.6% / 44.9% | 59.9% / 36.8% |

The optimized pipeline is clearly better on ORL. On LFW both pipelines are weak, and the baseline's colour features give it a 3-point edge in rank-1 accuracy. Raw-pixel KNN is not suited to unconstrained faces, with or without these changes.

## 1. Test setup

- **Hardware:** Intel Core i5-3470 @ 3.20 GHz (4 cores, 2012 desktop), 16 GB RAM, Windows 10 (build 19045). No webcam. (`results/environment.json`)
- **Software:** Python 3.12.1, OpenCV 4.14.0 (4 threads), NumPy 2.5.4, scikit-learn 1.9.1. OpenCV 5.0 could not be used: it removed `cv2.CascadeClassifier`.
- **Camera model for the simulation:** 640x480 at an ideal 30 fps. Real fps was not measured (no camera).
- **Datasets:**
  - **ORL / AT&T** via `fetch_olivetti_faces`: 40 people × 10 images, 64x64 gray.
  - **LFW (funneled)** via `fetch_lfw_people(min_faces_per_person=20, color=True, slice_=None)`: 62 people. To limit class imbalance, each person is capped at 50 random images, giving 2,063 images.
  - **Extended Yale B was not tested.** Both official download URLs (`vision.ucsd.edu/extyaleb/...` and `.../~leekc/ExtYaleDatabase/...`) returned HTTP 404 on 2026-11-14, so no substitute was used.
- **Splits** (`results/splits.json`), all per identity with seed 42:
  - Closed set: ORL 5 train / 5 test images per person; LFW 60% / 40%.
  - Open set: 25% of identities are never enrolled and act as impostors. They are split by identity into validation and test impostors. Known identities are split 50% enroll / 20% validation / 30% test.
  - Sizes: ORL 150 / 60 / 90 genuine and 50 / 50 impostor images (30 known, 10 unknown identities). LFW 749 / 299 / 454 genuine and 257 / 304 impostor images (46 known, 16 unknown identities).
- **Same code as the live system:** the offline evaluation calls the same `pipeline.py` functions as the live app.
  - LFW images are placed in a 640x480 frame and go through the live Haar detector. If no face is found, the dataset's face box is used instead; detection rates are reported.
  - ORL images are already tight crops, so for accuracy the whole image is the face box. For the latency stream they are padded and upscaled so the detector can find them.
- **Choices made without the test set:** K and the equalisation method were chosen on an inner validation split of the training data (`results/param_selection.csv`). Unknown thresholds were chosen on the validation split by minimising (FAR+FRR)/2. N was chosen from the ORL stream sweep. That sweep uses the same trials it reports, so N = 5 should be confirmed on the owner's live run. N = 5 is also the paper's value.

## 2. Latency definition and method

- **T_frame:** time from having a captured frame to having a label for it (gray + detect + features + classify), measured with `time.perf_counter()` inside `RecognitionTracker.process()`. Drawing is timed separately (`render_timing.csv`: 1.53 → 0.28 ms mean). `imshow` and `waitKey` are not included in the simulation.
- **T_recog:** time from the capture timestamp of the first frame in which a face is detected to the moment identity is confirmed. Confirmation requires N = 5 consecutive frames agreeing on the same known (non-Unknown) person. The on-screen timer shows exactly this value (`pipeline.RecognitionTracker`, unit test `test_tracker_latency_definition`).
- **Simulated stream** (`benchmark/eval_latency.py`):
  - **Trial structure:** each trial is 5 empty frames, then 40 frames of one test image placed in a 640x480 frame. Each frame gets small jitter: ±4 px shift, ±3% scale, ±4% brightness and Gaussian noise with σ = 2.
  - **Timing model:** frame *i* is captured at *i*/30 s. Processing time is the real measured time. The loop always takes the newest unprocessed frame, so frames are dropped if processing exceeds 33 ms. A camera that buffers frames would make a slow pipeline even slower.
  - **Trials:** LFW: 120 genuine + 40 impostor trials. ORL: 90 + 40. A trial that has not confirmed after 40 face frames (1.33 s) counts as "not confirmed".
- **Lower bound:** T_recog ≥ (N−1)/fps + T_frame. At 30 fps with N = 5 that is 133.3 ms + T_frame. The time between the sensor exposure and `read()` returning cannot be measured in software and is not included, on the webcam either.

## 3. Latency results

**Optimisation ladder, LFW stream** (`results/latency_ladder.csv`; each step adds one change; ms are means over frames with a face):

| Step | gray | detect | features | classify | T_frame mean / p95 | fps processed |
|---|---|---|---|---|---|---|
| 0 Baseline | 0.43 | 7.94 | 0.38 | 46.63 | 55.4 / 92.7 | 19.9 |
| 1 One neighbour search | 0.36 | 7.52 | 0.33 | 2.61 | 10.8 / 14.9 | 30.5 |
| 2 Gray-first DSP, 2,500-dim [0,1] | 0.15 | 7.41 | 0.25 | 0.97 | 8.8 / 11.8 | 30.5 |
| 3 Haar on 0.5x frame | 0.14 | 7.31 | 0.23 | 0.79 | 8.5 / 10.8 | 30.5 |
| 4 PCA 95% | 0.14 | 7.54 | 0.24 | 0.51 | 8.4 / 11.1 | 30.5 |
| 5 Largest face only | 0.13 | 7.20 | 0.21 | 0.46 | 8.0 / 10.1 | 30.5 |
| 6 ROI search | 0.13 | 4.04 | 0.21 | 0.41 | 4.8 / 6.7 | 30.6 |
| 7 CLAHE + K=2 | 0.12 | 4.02 | 0.28 | 0.46 | 4.9 / 6.8 | 30.6 |
| 8 N=5 consecutive (final) | 0.12 | 4.06 | 0.28 | 0.46 | 4.9 / 6.8 | 30.6 |

![stage breakdown](results/fig_stage_breakdown.png)

- **Where the time went:** the original pipeline's cost was almost all classification: sklearn on 7,500-dim vectors, called twice per face.
- **Downscaled detection:** running Haar on a 0.5x frame did not speed up frames with a face. With `minSize=80` OpenCV already skipped the small scales. It did speed up empty frames (4.4 → 3.3 ms) and raise the detection rate. The 0.25x scale (3.1 ms) was rejected because the detection rate fell from 97.3% to 93.5% (`detector_settings.csv`).
- **Final cost:** detection is now about 80% of the remaining ~5 ms.

**T_recog and outcomes on the simulated streams** (`latency_ladder*.csv`):

| | Baseline LFW | Final LFW | Baseline ORL | Final ORL |
|---|---|---|---|---|
| T_recog median / mean / p95 (ms) | 72.8 / 134.7 / 562.0 | 171.3 / 348.4 / 971.5 | 20.2 / 28.1 / 24.2 | 139.7 / 198.3 / 589.6 |
| Genuine trials confirmed | 63.3% | 50.8% | 43.3% | 50.0% |
| … as the correct person | 16.7% | 15.8% | 41.1% | 50.0% |
| … as a wrong person | 46.7% | 35.0% | 2.2% | **0%** |
| Impostors accepted | 60.0% | 47.5% | 35.0% | **0%** |

The baseline's low T_recog is not a speed advantage. It comes from the bug where the confirmation rule fires on the first frame (Section 6), which is also why its error rates are higher. The baseline's on-screen timer showed 0.5–0.6 s because it counted from program start, not from when a face appeared.

**Confirmation length N** (`confirm_n_sweep*.csv`, final pipeline):

| N | ORL median T_recog | ORL wrong / impostor accepted | LFW median T_recog | LFW wrong / impostor accepted |
|---|---|---|---|---|
| 1 | 8.0 ms | 2.2% / 2.5% | 8.7 ms | 49.2% / 70.0% |
| 3 | 73.1 ms | 1.1% / 2.5% | 88.7 ms | 49.2% / 62.5% |
| 5 | 139.7 ms | **0% / 0%** | 171.3 ms | 35.0% / 47.5% |
| 6 | 173.4 ms | 0% / 0% | 203.9 ms | 31.7% / 42.5% |
| 8 | 240.0 ms | 0% / 0% | 239.7 ms | 24.2% / 30.0% |

![N sweep](results/fig_n_sweep.png)

- **Trade-off:** smaller N gives lower latency but more wrong confirmations. N = 5 is the smallest N with no wrong or impostor confirmations on the controlled stream. N = 6 would put the ORL median inside the 0.15–0.20 s band (173 ms) with no accuracy gain on ORL.
- **What limits the target:** (N−1) frame periods (133 ms at 30 fps) plus every frame on which the classifier disagrees.
- **What could tighten the tail (not tested):**
  1. More stable per-frame labels: 100 webcam samples per person in the room where the system is used, which is what `main.py` collects. These are much closer to live frames than ORL or LFW splits.
  2. A tolerant rule such as "5 of the last 6 frames".
  3. A 60 fps camera, which halves the floor.
  4. A camera that does not fall to 15 fps in dim light. That would double every frame interval.

![T_recog histogram](results/fig_trecog_hist_orl.png)

## 4. Accuracy results

Full table: `results/accuracy_main.csv`. ROC/DET curves: `results/roc_*.csv`, `fig_det_orl.png`, `fig_det_lfw.png`.

| Dataset / config | Rank-1 | Macro P / R / F1 | Haar detect rate | Threshold | Test FAR | Test FRR | Mis-ID among accepted genuine |
|---|---|---|---|---|---|---|---|
| ORL baseline | 80.0% | .841 / .800 / .792 | n/a | 4639 | 50.0% | 32.2% | 6.7% |
| ORL baseline, as shipped (4000) | | | | 4000 | 2.0% | 54.4% | 2.2% |
| ORL optimized | **88.0%** | .899 / .880 / .881 | n/a | 6.79 | **10.0%** | **24.4%** | 3.3% |
| LFW baseline | **30.2%** | .312 / .289 / .279 | 94.7% | 5513 | 57.6% | 44.9% | 39.0% |
| LFW baseline, as shipped (4000) | | | | 4000 | 0.7% | 97.6% | 0.9% |
| LFW optimized | 27.2% | .338 / .257 / .271 | 96.9% | 9.52 | 59.9% | 36.8% | 43.2% |

- **The baseline's shipped threshold of 4000** rejects 97.6% of genuine LFW faces. It is tuned for near-duplicate webcam enrollment, not for these datasets.
- **Open-set rejection on LFW is close to chance** for both pipelines.
- **Live default threshold:** 9.52, the LFW validation value.

**DSP ablation** of the final pipeline (`results/ablation.csv`, test split, rank-1 / open-set accuracy):

| Variant | ORL | LFW |
|---|---|---|
| Final (CLAHE, Gaussian 3x3, PCA 95%, K=2, 50x50) | 88.0% / 78.6% | 27.2% / 28.1% |
| No Gaussian filter | 87.0% / 82.9% | 27.5% / 28.6% |
| Gaussian 5x5 | 89.0% / 79.3% | 27.4% / 27.8% |
| No histogram equalisation | 88.5% / 76.4% | **18.7%** / 25.9% |
| Global HE instead of CLAHE | 85.0% / 69.3% | 28.4% / 25.2% |
| No PCA (2,500-dim) | 89.0% / 75.7% | 27.0% / 28.6% |
| K=1 | 88.0% / 81.4% | 27.2% / 31.0% |
| K=5 | 83.5% / 65.0% | 28.5% / 28.6% |
| K=7 | 79.5% / 57.9% | 29.3% / 25.7% |
| 32x32 features | 88.0% / 81.4% | 27.3% / 27.6% |
| No [0,1] normalisation | 88.0% / 78.6% | 27.2% / 28.1% |

What the ablation shows:

- **Equalisation is the DSP step that matters most.** Without it, LFW accuracy drops from 27.2% to 18.7%.
- **CLAHE beats global HE on ORL** (+3.0 points rank-1, +9.3 open-set). On LFW, global HE is 1.2 points better.
- **The Gaussian filter has no measurable accuracy effect** on these datasets (±1 point). Its expected benefit, suppressing webcam sensor noise, is not represented in clean dataset images, and that was not tested.
- **[0,1] normalisation does not change accuracy:** a uniform scale does not change neighbour order. It only rescales the threshold.
- **PCA:** accuracy reaches its plateau at about 60 components on ORL (88.0%, 92% of variance) and about 100–150 on LFW (27.3–28.0%) (`pca_curve.csv`, `fig_pca_curve.png`).

![PCA curve](results/fig_pca_curve.png)

## 5. Limitations and what could not be tested

- **No live measurement.** There was no webcam, so real fps, auto-exposure fps drops and sensor-to-`read()` delay are unmeasured. The live timer and `benchmark/live_latency.py` use the same code as the simulation. The live script was only run on a synthetic video.
- **Extended Yale B** could not be downloaded (HTTP 404), so the illumination claims for HE/CLAHE are tested only indirectly (ORL, LFW).
- **The simulated video is a jittered still image.** A real person moves, blinks and changes pose, so real label stability may be lower or higher.
- **N = 5 was chosen** from the same ORL stream trials it is reported on.
- **LFW has no frontal-only control**, and raw-pixel KNN is near its limit there. Results on LFW should not be read as the kiosk use case.
- **Migrated data:** `migrate_data.py` converts old samples approximately, because they were already colour-equalised and resized. Re-enrolling is recommended.
- **Text-to-speech** is now non-blocking by construction; its former blocking time was not measured.
- **Timing noise:** a few ladder steps show small timing noise on the ORL stream (for example step 5's mean of 9.4 ms against 7.5 ms for step 4, with the same work per frame). Differences under ~1 ms between steps should not be read as real.

## 6. Statements in the paper that no longer match the code or results

1. **Feature vector:** the paper says 2,500-dim grayscale. The old code used 7,500-dim colour. The code now uses 2,500-dim grayscale, then PCA to 95% variance: 78 components on the ORL training split, 244 on LFW, and a different number for each live enrollment.
2. **K:** paper Table I says K = 2; the old code used K = 5. The code now uses K = 2, which tied with K = 1 on inner validation.
3. **Normalisation to [0,1]:** claimed in the paper, missing in the old code, now implemented.
4. **Order of operations:** the paper says gray → Gaussian → HE. The old code blurred the colour frame and the blur never reached the features at all. Now: gray → Gaussian (on the face crop) → CLAHE → resize → [0,1].
5. **Histogram equalisation:** the code now uses CLAHE (clip 2.0, 4x4 tiles), chosen on validation. The paper should say CLAHE, or report both.
6. **Eigenfaces / PCA:** not in the paper; now part of the pipeline.
7. **Gaussian filter benefit:** no accuracy benefit is measurable on ORL/LFW. Do not claim one without new evidence.
8. **5-frame confirmation:** the old code could confirm on a single frame. It now really requires 5 consecutive agreeing frames.
9. **Latency 0.15–0.20 s:** the old on-screen number did not measure recognition latency. On simulated 30 fps streams the median T_recog is 0.140 s (ORL) and 0.171 s (LFW), but the mean (0.198 / 0.348 s) and p95 (0.59 / 0.97 s) are higher. A live number is still missing.
10. **Duplicate prevention:** claimed in the paper, missing in the old code, now implemented (per session).
11. **Unknown threshold:** any value quoted from the old code (4000) is in raw-pixel units and no longer applies. The new default is 9.52.
12. **Haar detector settings:** `minNeighbors` is now 6 on a 0.5x frame, with ROI search around the last box.
13. **Accuracy figures:** any accuracy figures in the paper should be checked against Section 4. Rank-1 accuracy is 88.0% on ORL and 27.2% on LFW. Open-set FAR / FRR on ORL is 10.0% / 24.4%.

## 7. How to fill in the live numbers

On the laptop with the webcam, after enrolling at least two people with `python main.py`:

```bash
python benchmark/live_latency.py --trials 20             # optimized
python benchmark/live_latency.py --trials 20 --baseline  # original pipeline
```

Each run writes `results/live/<time>_<config>_summary.json`. It contains the real camera fps, T_recog (mean, median, p95) and the per-stage T_frame. Copy these numbers into the Summary of this report. If the measured fps is 15, add light or turn off the camera's low-light compensation, and say so.

## Files in results/

| Topic | Files |
|---|---|
| Accuracy | `accuracy_main.csv`, `ablation.csv`, `pca_curve.csv`, `param_selection.csv`, `roc_{orl,lfw}_{baseline,optimized}.csv`, `thresholds.json`, `splits.json` |
| Latency | `latency_ladder.csv`, `latency_ladder_orl.csv`, `latency_frames_<step>[_orl].csv` (per-frame stage times), `latency_trials_<step>[_orl].csv` (per-trial T_recog), `confirm_n_sweep[_orl].csv`, `render_timing.csv`, `detector_settings.csv` |
| Environment and logs | `environment.json`, `*_log.txt` |
| Figures | `fig_stage_breakdown.png`, `fig_tframe_hist.png`, `fig_trecog_hist.png`, `fig_trecog_hist_orl.png`, `fig_n_sweep.png`, `fig_det_orl.png`, `fig_det_lfw.png`, `fig_pca_curve.png` |
