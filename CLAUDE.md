# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CPU-only face recognition attendance system (NED University DSP course project, subject of a research paper). Pipeline: Haar cascade detection → DSP preprocessing → KNN classifier. The DSP preprocessing story (grayscale, Gaussian filtering, histogram equalization, normalization, resize, flatten) is the core of the paper, so keep it central and don't swap in deep learning models, GPU code or new frameworks.

`CLAUDE_CODE_PROMPT.md` describes a pending task: reduce recognition latency to 0.15–0.20 s, benchmark on ORL/LFW/Yale B, and write `CHANGES.md` / `REPORT.md`. It lists known bugs in the current code and strict honesty rules for reported numbers. Read it before doing latency, accuracy or benchmarking work.

## Commands

No build system, test suite, linter or `requirements.txt` yet. Run all scripts from the repo root, because paths such as `data/...`, `image.png` and `Attendance/` are relative to the working directory.

```bash
pip install opencv-python scikit-learn numpy pyttsx3 streamlit pandas

python main.py                 # enroll one person (prompts for name, captures 100 webcam samples)
python marking_attendance.py   # live recognition; W = mark attendance, Q = quit
streamlit run webapp.py        # dashboard for today's attendance CSV
```

`marking_attendance.py` fails if `data/facesData.pkl` / `data/names.pkl` don't exist (they are not shipped, so run `main.py` first). It also expects an `Attendance/` folder, which it does not create.

## Architecture

There are three standalone scripts with no shared module. The preprocessing code is **duplicated** in `main.py` and `marking_attendance.py`, so any change to features must be made in both, or the stored training data stops matching live features.

- **Shared preprocessing (both scripts):** Gaussian blur (3x3) on the full BGR frame → grayscale → `detectMultiScale(scaleFactor=1.2, minNeighbors=8, minSize=(80,80))` → crop face from the *color* frame → per-channel `equalizeHist` → resize 50x50 → flatten to a 7,500-dim raw-pixel vector (no [0,1] normalization).
- **Enrollment (`main.py`):** keeps every 5th detected face until it has 100. It appends to `data/facesData.pkl` (numpy array, N×7500) and `data/names.pkl` (a flat list with one label per sample, so the name is repeated N times). Rows in the two files must stay aligned.
- **Recognition (`marking_attendance.py`):** retrains `KNeighborsClassifier(k=5, euclidean, distance-weighted)` from the pickles on every start. If the mean distance to the 5 neighbours is above `UNKNOWN_THRESHOLD = 4000` (raw pixel units, so it must be re-tuned if the feature scale or dimension changes), the face is labelled "Unknown". A rolling majority vote over `CONFIRM_FRAMES = 5` predictions smooths the label. The on-screen timer runs from program start or the last reset, not from when a face first appears. The camera frame is resized to 640x480 and pasted into `image.png` at `[100:580, 110:750]`. Attendance is written to `Attendance/Attendance_DD-MM-YYYY.csv`, and pyttsx3 speech blocks the loop.
- **Dashboard (`webapp.py`):** Streamlit app that reads only today's CSV and depends on the column header `Name of Student`. Keep the CSV format (`Name of Student`, `Time when attendance marked`, time as `HH-MM-SS`) unchanged. Don't redesign the UI.
