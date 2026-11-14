# Face Recognition Attendance System

A real-time, CPU-only face recognition attendance system built with Python, OpenCV and a KNN classifier. A webcam feed goes through a classic DSP preprocessing chain (grayscale, Gaussian low-pass, contrast-limited histogram equalisation, normalisation, resize) and a PCA (Eigenfaces) + KNN classifier. Attendance is written to a CSV file, with voice feedback. No GPU and no deep learning models are needed.

Measured latency, accuracy and the test method are in [REPORT.md](REPORT.md). Every change from the original version is listed in [CHANGES.md](CHANGES.md).

---

## Demonstration

![Face Recognition Demo](demo.png)

> The system recognises a registered student, draws a green box with their name, and shows how long recognition took.

---

## Features

- Haar cascade face detection on a 0.5x downscaled grayscale frame
- DSP feature chain: grayscale → 3x3 Gaussian low-pass → CLAHE → 50x50 resize → [0,1] normalisation (2,500 features)
- PCA (Eigenfaces, 95% of variance) + distance-weighted KNN (K = 2), one neighbour search per face
- Unknown-person rejection by mean distance to the K nearest neighbours
- Identity confirmed only after **N = 5 consecutive frames** agree on the same known person
- On-screen timer showing the true recognition latency: from the first frame in which the face was detected to confirmation
- Attendance logged to a date-stamped CSV; the `Attendance/` folder is created automatically
- Each person can be marked only once per session (in-session duplicate prevention)
- Non-blocking voice feedback (text-to-speech runs in a background thread)
- Live camera fps shown on screen
- The original implementation is kept runnable in `baseline/` for comparison

---

## Project Structure

```
├── main.py                   # enroll a person (webcam, 100 samples)
├── marking_attendance.py     # live recognition + attendance
├── webapp.py                 # Streamlit dashboard for today's CSV
├── pipeline.py               # shared DSP + PCA/KNN pipeline, timing, confirmation rule
├── display.py                # drawing of the live window
├── migrate_data.py           # one-time conversion of data from the original version
├── baseline/                 # the original main.py / marking_attendance.py (data in data/baseline/)
├── benchmark/                # offline + live evaluation scripts (see below)
├── tests/test_pipeline.py    # unit tests
├── data/
│   ├── haarcascade_frontalface_default.xml
│   ├── facesData.pkl, names.pkl     # enrolled samples (created by main.py)
│   ├── model.pkl                    # fitted PCA + KNN (created automatically)
│   └── baseline/                    # same samples in the original 7,500-dim format
├── Attendance/Attendance_DD-MM-YYYY.csv
├── results/                  # benchmark CSVs and figures
├── image.png                 # background of the live window
├── REPORT.md, CHANGES.md
└── requirements.txt
```

---

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

OpenCV must be a 4.x version. OpenCV 5 removed the Haar cascade classifier from the main package.

---

## How to Use

Run every command from the project folder.

**Step 1: Enroll each person**

```bash
python main.py                 # asks for the name, captures 100 face samples
python main.py --name Rizwan   # or give the name directly
```

This saves the samples and retrains the PCA + KNN model (`data/model.pkl`).

*Upgrading from the original version?* If you already have `data/facesData.pkl` from the old code, run `python migrate_data.py` once. It converts the samples to the new feature format and keeps the old files in `data/baseline/`. Re-enrolling gives better accuracy, because the conversion is approximate.

**Step 2: Mark attendance**

```bash
python marking_attendance.py
```

| Key | Action |
|-----|--------|
| `W` | Mark attendance for the confirmed person |
| `Q` | Quit |

Options: `--threshold X` (unknown-rejection threshold), `--confirm-frames N`, `--camera I`, `--no-tts`, `--timing-csv file.csv` (per-frame stage timings).

**Step 3: Dashboard**

```bash
streamlit run webapp.py
```

Attendance is saved to `Attendance/Attendance_DD-MM-YYYY.csv` with the columns `Name of Student`, `Time when attendance marked`.

---

## How the Recognition Timer Works

- **Waiting for face** (grey): no face has been detected yet.
- **Recognizing: X.XXs** (orange): starts at the capture time of the first frame in which a face is detected.
- **Recognized in: X.XXs** (green): frozen when 5 consecutive frames agree on the same known person. This is the end-to-end recognition latency T_recog.

The timer resets when the face is gone for 20 consecutive frames, or after attendance is marked. If the confirmed person is replaced by someone else (5 disagreeing frames), recognition starts again.

In the original version the timer started when the program started, so it included camera start-up and the time before the person stepped in. That made it look like 0.5–0.6 s even though it wasn't measuring recognition. See REPORT.md.

---

## How Unknown Persons Are Handled

For each face, the system finds the K = 2 nearest enrolled samples in PCA space. If their mean Euclidean distance is above the unknown threshold, the face is labelled **Unknown** and cannot be confirmed or marked. The default threshold was chosen on a validation split of LFW (see REPORT.md). Because real webcams and lighting differ, check it on your own setup and adjust with `--threshold`.

---

## Benchmarks

```bash
python benchmark/run_all.py                         # everything offline (ORL + LFW), ~1 h on an i5-3470
python benchmark/live_latency.py --trials 20        # live webcam trials (optimized)
python benchmark/live_latency.py --trials 20 --baseline
python -m pytest tests                              # unit tests (or: python tests/test_pipeline.py)
```

Datasets are downloaded automatically to `datasets/` (git-ignored). Results go to `results/`.

---

## Face Angle Tolerance

The system uses a frontal Haar cascade, which works best on straight-facing input. Observed in the original version:

| Face Angle | Detection | Recognition |
|------------|-----------|-------------|
| 0° (straight) | Excellent | Excellent |
| ±10° | Good | Good |
| ±15° | Marginal | Often fails |
| ±20° and beyond | Fails | Fails |

---

## Known Limitations

- Performance degrades at face angles beyond ±15 degrees.
- Raw-pixel KNN is weak in unconstrained conditions. On LFW, accuracy is low (see REPORT.md); the system is intended for a controlled, front-facing kiosk setup.
- Recognition accuracy depends on the number and quality of samples collected per person.
