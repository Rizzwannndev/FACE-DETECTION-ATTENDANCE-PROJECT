# Face Recognition Attendance System

A real-time face recognition based attendance system built with Python, OpenCV, and KNN classification. The system detects and recognizes faces through a webcam feed, marks attendance into a CSV file, and provides audio feedback all without requiring a GPU.

---

## Demonstration

![Face Recognition Demo](demo.png)

> The system recognizes a registered student and displays their name with a green bounding box and a real-time recognition timer.

---

## Features

- Real-time face detection using Haar Cascade classifier
- KNN-based face recognition trained on collected face samples
- Unknown person rejection using Euclidean distance thresholding
- Prediction confidence buffer to prevent label flickering
- Real-time recognition timer displayed on the camera feed
- Automatic timer reset when face disappears or attendance is marked
- Attendance logging to a date-stamped CSV file
- Voice feedback using text-to-speech on attendance events
- Custom background overlay on the OpenCV window

---

## Project Structure

```
Face-Recognition-Attendance-System/
│
├── data/
│   ├── facesData.pkl                    # Stored face samples
│   ├── names.pkl                        # Stored student names/labels
│   └── haarcascade_frontalface_default.xml
│
├── Attendance/
│   └── Attendance_DD-MM-YYYY.csv        # Auto-generated attendance files
│
├── image.png                            # Background image for OpenCV window
├── main.py                              # Face data collection script
├── marking_attendance.py                # Main attendance marking script
├── webapp.py                            # Web application interface
└── README.md
```

---

## Requirements

- Python 3.x
- OpenCV
- scikit-learn
- NumPy
- pyttsx3

Install all dependencies with:

```bash
pip install opencv-python scikit-learn numpy pyttsx3
```

---

## How to Use

**Step 1: Collect Face Data**

Run `main.py` to collect face samples for a student. Enter the student's name when prompted. The script captures multiple face samples through the webcam and saves them to `data/facesData.pkl` and `data/names.pkl`.

```bash
python main.py
```

Repeat this step for every student you want to register.

**Step 2: Mark Attendance**

Run `marking_attendance.py` to start the live recognition system.

```bash
python marking_attendance.py
```

Once the window opens, position your face in front of the camera. The system will detect and recognize you automatically.

| Key | Action |
|-----|--------|
| `W` | Mark attendance for the currently recognized person |
| `Q` | Quit the application |

Attendance is saved to `Attendance/Attendance_DD-MM-YYYY.csv` with the student name and timestamp.

---

## How the Recognition Timer Works

When the program starts, a timer begins counting in the top-left corner of the camera feed in orange, labeled **"Recognizing: X.XXs"**.

The moment a registered student is confirmed across multiple consecutive frames, the timer freezes and turns green, displaying **"Recognized in: X.XXs"**.

The timer resets automatically when:
- The face leaves the frame for approximately 20 consecutive frames (~0.5 seconds)
- Attendance is successfully marked by pressing `W`

This allows the system to independently measure recognition time for each new person.

---

## Face Angle Tolerance

The system uses a frontal Haar Cascade classifier, which performs best on straight-facing input. The following table summarizes observed performance at different face angles:

| Face Angle | Detection | Recognition |
|------------|-----------|-------------|
| 0° (straight) | Excellent | Excellent |
| ±10° | Good | Good |
| ±15° | Marginal | Often fails |
| ±20° and beyond | Fails | Fails |

For best results, face the camera directly. Collecting training samples at slight angles can improve tolerance.

---

## How Unknown Persons Are Handled

The system computes the average Euclidean distance between a detected face and its 5 nearest neighbors in the training data. If this distance exceeds the threshold of **4000**, the person is labeled **"Unknown"** and attendance is not marked, even if they resemble a registered student.

---

## Attendance CSV Format

Each attendance session generates or appends to a CSV file named by date:

```
Attendance_15-05-2025.csv
```

| Name of Student | Time when attendance marked |
|-----------------|-----------------------------|
| Rizwan          | 10-35-42                    |

---

## Known Limitations

- Performance degrades at face angles beyond ±15 degrees
- Recognition accuracy depends on the number and quality of training samples collected per person
- Requires adequate lighting for reliable detection
- Not suitable for large-scale deployments without switching to a deep learning backend

---

## License

This project is open source and available under the [MIT License](LICENSE).
