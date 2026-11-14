# Task: Bring recognition latency of the Face Recognition Attendance System down to 0.15–0.20 s, test on real face datasets, and document everything

## 1. Context (read this fully before touching code)

Repo: https://github.com/Rizzwannndev/Face-Detection-Attendance-System
Owner: Rizwan Waseem (NED University, DSP course TC-212, Complex Engineering Problem).

This is a lightweight, CPU only face recognition attendance system written in Python:

- `main.py` enrolls a person: webcam -> Gaussian blur -> grayscale -> Haar cascade detection -> crop face (from the COLOR frame) -> per channel histogram equalization -> resize 50x50 -> stores 100 samples in `data/facesData.pkl` and `data/names.pkl`.
- `marking_attendance.py` is the live recognizer: same preprocessing, then a scikit-learn KNN (k=5, euclidean, distance weighted), an unknown rejection rule (mean distance to 5 neighbours > `UNKNOWN_THRESHOLD = 4000` -> "Unknown"), a 5 frame majority vote buffer (`CONFIRM_FRAMES`), an on-screen "Recognizing / Recognized in X.XXs" timer, CSV logging on key `W`, and pyttsx3 voice feedback.
- `webapp.py` is a Streamlit dashboard that reads the day's CSV. Do not redesign it.
- `data/facesData.pkl` and `data/names.pkl` are NOT in the repo, so there is no enrolled data. You will need datasets (section 5) and/or the enrollment script.

The project is the subject of a research paper whose abstract has been accepted. The paper describes the system as a DSP preprocessing pipeline (grayscale conversion, Gaussian low pass filtering, histogram equalization, normalization to [0,1], resize, flatten) feeding a KNN classifier. The DSP angle is the whole point of the paper, so it must stay central.

The abstract states a recognition latency of **0.15–0.20 s**. The currently measured value shown by the on-screen timer is about 0.50–0.60 s. Your job is to make the real, measured system genuinely reach 0.15–0.20 s, and to prove it with honest measurements.

### Important scope limit
A much bigger upgrade of this project was attempted before and it was too much. **Keep this one small and focused.** No deep learning models, no GPU, no new frameworks, no rewrite into a big package architecture, no new UI. Same idea, same DSP + KNN story, just faster, correct, and properly measured. Keep the file names `main.py`, `marking_attendance.py`, `webapp.py` working as entry points. Small helper modules (for example `pipeline.py`, `benchmark/`) are fine.

## 2. Problems already found in the current code (verify each one yourself)

1. **The timer does not measure recognition latency.** `timer_start` is set at program start and on reset, not when a face first appears. So "Recognized in 0.55 s" includes camera warm up and the time before the person stepped in front of the camera. The measurement itself is wrong, not only the speed.
2. **The 5 frame confirmation buffer does not actually wait 5 frames.** After a reset the buffer is empty, so on the first frame it holds one label and `max(set(buffer), key=buffer.count)` returns that label immediately. Confirmation can therefore fire on a single frame. The paper says it needs 5 consistent frames. Make the code do what is claimed (or a clearly documented variant like N consecutive agreeing frames).
3. **Two neighbour searches per face per frame:** `knn.kneighbors()` and then `knn.predict()`. The label can be computed from the same neighbours.
4. **Brute force KNN on 7,500 dimensional raw color vectors** (50x50x3). The paper says the feature vector is 2,500 (grayscale 50x50). Distance cost grows with dimension and with number of stored samples.
5. **No normalization to [0,1]** in code, although the paper says it is done. `UNKNOWN_THRESHOLD = 4000` is in raw pixel units and will need re-tuning if features change.
6. **Order of DSP operations differs from the paper:** code blurs the full 3 channel frame, then converts to gray. Paper says gray first, then Gaussian filter. Gray first is also cheaper.
7. **Haar detection runs on the full resolution frame every frame** with `scaleFactor=1.2, minNeighbors=8, minSize=(80,80)`. This is likely the biggest per frame cost.
8. **pyttsx3 `runAndWait()` blocks the main loop**, and `pyttsx3.init()` is called on every key press.
9. Paper claims an in-session duplicate prevention set; the code has none. `Attendance/` folder is not created if missing.
10. Paper Table I says K = 2, code uses K = 5. Note the mismatch in the report; pick the value the experiments support.

## 3. Goal and how latency must be defined

Define and measure two things, and report both:

- **Per frame processing time (T_frame):** time from having a captured frame to having a label for it (preprocess + detect + features + classify). Report mean, median, p95, and a per stage breakdown.
- **End to end recognition latency (T_recog):** time from the capture timestamp of the **first frame in which the face is detected** to the moment identity is **confirmed** (after the confirmation rule is satisfied). This is the number that must land in **0.15–0.20 s**. The on-screen timer must show exactly this quantity.

Note the arithmetic: at 30 fps, confirming over 5 frames already costs about 0.133–0.167 s of frame interval alone, so per frame processing must comfortably stay under one frame period (target under ~25 ms on a normal laptop CPU) or the target is impossible. Choose the confirmation length N based on measurements, and report the trade off (smaller N = lower latency but more risk of a wrong confirmation). Also check the actual camera fps: many webcams silently drop to 15 fps in dim light because of auto exposure, which doubles latency. Request 30 fps and log the real fps.

## 4. Non negotiable honesty rules

- Every number in the report must come from a run you actually did, with the script and command that produced it. No estimated, rounded up, or "expected" figures presented as results.
- If after reasonable effort the measured T_recog is not within 0.15–0.20 s, **say so clearly** at the top of the report, give the real number, explain what limits it, and list what it would take to get there. Do not change the latency definition, hide frames, cherry pick runs, or tune on the test set to make the number fit.
- Keep the original pipeline runnable as a **baseline** (for example a `--baseline` flag or a `baseline/` copy) so every improvement is compared against the old code on the same machine and data.
- Accuracy must not quietly collapse for the sake of speed. Report accuracy for baseline and new pipeline side by side.
- Record the hardware used (CPU model, RAM, OS, Python and OpenCV versions, camera resolution and real fps).

## 5. Work plan

Work on a new git branch, e.g. `latency-optimization`. Commit in small logical steps with clear messages. Do not push unless asked.

### Phase A: Measure first
1. Add a lightweight timing harness (e.g. `time.perf_counter()` around each stage) that can be switched on with a flag and writes per frame timings to CSV.
2. Fix the timer definition (section 3) so the measurement is meaningful, then measure the **baseline** T_frame and T_recog before optimizing anything. Save these numbers.

### Phase B: Optimize (suggestions, measure each one, keep only what helps)
Apply changes one at a time and measure after each. Candidates, roughly in order of expected payoff:
- Convert to grayscale first, then Gaussian blur, matching the paper.
- Run Haar detection on a downscaled gray frame (e.g. half or quarter size) and scale boxes back up; consider `scaleFactor` around 1.1–1.3 and a smaller `minSize` in downscaled coordinates; re-check false positives.
- Detect only every k frames and track the box in between (or search only a ROI around the last box), falling back to a full search when the face is lost.
- Grayscale 50x50 features normalized to [0,1] (2,500 dims) as the paper describes; consider a smaller size (e.g. 32x32) only if accuracy holds.
- **PCA (Eigenfaces) before KNN.** This fits the DSP narrative perfectly (subspace projection / signal decomposition) and cuts distance cost a lot. Fit PCA on enrollment data only, choose components by explained variance, save the PCA model alongside the pkl files.
- A single neighbour search per face; derive both the label and the distance for unknown rejection from it.
- Optionally CLAHE instead of global histogram equalization if it improves accuracy under uneven light at similar cost (DSP friendly, report it).
- Proper N frame confirmation (section 2, item 2) with N chosen from data.
- Move pyttsx3 to a background thread / queue so it never blocks capture; init it once.
- Skip unnecessary work in the display path (only composite onto the background image what is needed; do not resize twice).
- Optionally capture frames in a separate thread so the loop always works on the latest frame.

Re-tune `UNKNOWN_THRESHOLD` for the new feature space using data (section 6), not by guessing.

### Phase C: Keep behaviour intact
- Enrollment still works and writes compatible data (or add a one-time migration if the feature format changes; document it).
- `W` marks attendance, `Q` quits, CSV format unchanged so `webapp.py` still works. Add the in-session duplicate prevention set the paper describes and create `Attendance/` if missing.
- Update `README.md` sections that are now wrong (timer explanation, features, how to run benchmarks).

## 6. Testing on real face datasets

The system cannot be judged only by a webcam demo. Evaluate offline on public datasets that are easy to get in Python:

- **ORL / AT&T** (via `sklearn.datasets.fetch_olivetti_faces`): 40 people x 10 images, controlled. Good sanity check.
- **LFW** (via `sklearn.datasets.fetch_lfw_people`, e.g. `min_faces_per_person=20` or 30): unconstrained, real world, the standard benchmark the paper already cites as future work.
- **Extended Yale B (cropped)** if you can download it: strong illumination variation, directly tests the DSP claims (histogram equalization / CLAHE). If it cannot be downloaded, say so and skip it rather than substituting something without saying.

If a download is blocked, report that instead of faking results. Put datasets under a gitignored `datasets/` folder; never commit them.

For each dataset, using the exact same preprocessing and classifier as the live system:
1. Per identity split into enrollment (train) and test images with a fixed random seed; report the split.
2. **Closed set identification:** rank-1 accuracy, plus macro precision / recall / F1.
3. **Open set / unknown rejection:** hold out a set of identities entirely (never enrolled) and use them as impostors. Sweep the unknown threshold and report FAR, FRR, and an ROC or DET curve; choose the operating threshold on a validation split, then report on the test split.
4. **DSP ablation** (this is valuable for the paper): accuracy with and without Gaussian filtering, with global HE vs CLAHE vs none, with and without PCA, and for a couple of K values (include K = 2 and K = 5).
5. **Latency on datasets:** per image processing time per stage. Additionally simulate the live stream by feeding sequences of test images as frames at 30 fps and computing T_recog with the real confirmation rule, so latency is reproducible without a webcam.
6. Compare **baseline vs optimized** on every metric.

Also add a script the owner can run on his own laptop with a webcam (e.g. `benchmark/live_latency.py`) that runs M trials (person steps out of frame, steps in, gets confirmed) and saves each trial's T_frame and T_recog to CSV with summary stats. If you cannot access a webcam yourself, write the script, test it with a video file or image sequence, and state clearly in the report that the live numbers must be filled in from the owner's run.

Make all evaluation reproducible with one command, for example `python benchmark/run_all.py`, and fixed seeds.

## 7. Deliverables

1. **Updated code** on the branch, runnable with the same entry points, plus `requirements.txt` with pinned versions.
2. **`CHANGES.md`** at repo root. One entry per change, in the order made. Keep each entry very short, like:

   ```
   ## 3. Haar detection on half-size frame
   - What: detectMultiScale now runs on a 0.5x downscaled gray frame; boxes scaled back.
   - Why: detection was ~X ms of ~Y ms per frame; downscaling cuts it to ~Z ms with no extra false positives on the test set.
   - Files: marking_attendance.py, pipeline.py
   ```
   Reasoning is one or two lines max. Include the measured effect where you have it.
3. **`REPORT.md`** (brief, about 2–4 pages worth): 
   - Summary at the top: final T_frame and T_recog (mean, median, p95), whether the 0.15–0.20 s target is met, final accuracy numbers.
   - Test setup: hardware, software versions, datasets, splits, seeds.
   - Latency method and the exact definition used.
   - Results tables: baseline vs optimized latency (per stage), accuracy per dataset, open set FAR/FRR at the chosen threshold, DSP ablation table.
   - Plots saved in `results/` (latency histogram, per stage bar chart, ROC/DET, accuracy vs PCA components) and referenced from the report.
   - Limitations and anything that did not work or could not be tested.
   - A short list of statements in the current paper that no longer match the code or results (for example feature size, K value, normalization, latency, duplicate prevention), so the paper can be corrected later. Do not edit the paper itself.
4. **`results/`** folder with raw CSVs and figures generated by the scripts.

## 8. Definition of done

- On the same machine, the optimized pipeline is measured against the baseline with the scripts in the repo.
- On-screen timer shows true end to end recognition latency as defined in section 3.
- T_recog is within 0.15–0.20 s on the owner's live run or the simulated stream, or the report clearly says it is not and why.
- Dataset results for at least ORL and LFW exist, with both closed set accuracy and open set rejection.
- `CHANGES.md` and `REPORT.md` exist and every number in them traces back to a script output in `results/`.
- Enrollment, attendance marking, CSV output and the Streamlit dashboard still work.

Before you start editing, give me a short plan (5–10 lines) with what you measured in the baseline, then proceed.
