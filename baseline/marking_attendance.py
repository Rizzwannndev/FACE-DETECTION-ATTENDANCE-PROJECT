from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import csv
import time
from datetime import datetime
import pyttsx3

faceCascade = cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
vidCapt = cv2.VideoCapture(0)

imgBackground = cv2.imread("image.png")

with open('data/baseline/names.pkl', 'rb') as f:
    LABELS = pickle.load(f)
with open('data/baseline/facesData.pkl', 'rb') as f:
    FACES = pickle.load(f)

knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')
knn.fit(FACES, LABELS)

NamesCol = ['Name of Student', 'Time when attendance marked']

UNKNOWN_THRESHOLD = 4000
CONFIRM_FRAMES = 5
prediction_buffer = []
final_label = "Unknown"

# Timer variables
timer_start = time.time()
timer_stopped = False
timer_stopped_value = 0.0
recognized_once = False

# Tracks how many consecutive frames had no face
no_face_counter = 0
NO_FACE_RESET_FRAMES = 20  # Reset timer after this many consecutive frames with no face

def reset_timer():
    return time.time(), False, 0.0, False, []

while True:
    ret, frame = vidCapt.read()
    if not ret:
        break

    blurred = cv2.GaussianBlur(frame, (3, 3), 0)
    colTrans = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    f = faceCascade.detectMultiScale(colTrans, scaleFactor=1.2, minNeighbors=8, minSize=(80, 80))

    attendance = None

    if len(f) == 0:
        no_face_counter += 1
        # If face disappears for enough frames after recognition, reset
        if recognized_once and no_face_counter >= NO_FACE_RESET_FRAMES:
            timer_start, timer_stopped, timer_stopped_value, recognized_once, prediction_buffer = reset_timer()
            no_face_counter = 0
    else:
        no_face_counter = 0  # Reset counter as soon as face appears again

    for (x1, y1, w1, h1) in f:
        cropImage = frame[y1:y1+h1, x1:x1+w1, :]
        channels = cv2.split(cropImage)
        eq_channels = [cv2.equalizeHist(ch) for ch in channels]
        cropImage = cv2.merge(eq_channels)
        resizedImage = cv2.resize(cropImage, (50, 50)).flatten().reshape(1, -1)

        distances, _ = knn.kneighbors(resizedImage)
        avg_distance = np.mean(distances[0])

        if avg_distance > UNKNOWN_THRESHOLD:
            label = "Unknown"
        else:
            label = knn.predict(resizedImage)[0]

        prediction_buffer.append(label)
        if len(prediction_buffer) > CONFIRM_FRAMES:
            prediction_buffer.pop(0)

        final_label = max(set(prediction_buffer), key=prediction_buffer.count)

        if final_label != "Unknown" and not recognized_once:
            recognized_once = True
            timer_stopped = True
            timer_stopped_value = time.time() - timer_start

        t = time.time()
        date = datetime.fromtimestamp(t).strftime("%d-%m-%Y")
        timeStamp = datetime.fromtimestamp(t).strftime("%H-%M-%S")

        cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (0, 255, 0), 2)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1 - 40), (x1 + w1, y1), (0, 0, 0), -1)
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.putText(frame, final_label, (x1, y1 - 12), cv2.FONT_HERSHEY_DUPLEX, 0.82, (255, 255, 255), 1)

        attendance = [final_label, str(timeStamp)]

    if timer_stopped:
        display_time = timer_stopped_value
        timer_color = (0, 255, 0)
        timer_prefix = "Recognized in: "
    else:
        display_time = time.time() - timer_start
        timer_color = (0, 200, 255)
        timer_prefix = "Recognizing: "

    timer_text = f"{timer_prefix}{display_time:.2f}s"

    (text_w, text_h), _ = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (8, 8), (18 + text_w, 30 + text_h), (0, 0, 0), -1)
    cv2.putText(frame, timer_text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, timer_color, 2)

    frame_resized = cv2.resize(frame, (640, 480))
    imgBackground[100:100+480, 110:110+640] = frame_resized

    cv2.imshow("WebCam", imgBackground)
    waitTime = cv2.waitKey(1) & 0xff

    if waitTime == ord('w'):
        if attendance is not None and final_label != "Unknown":
            file_path = "Attendance/Attendance_" + date + ".csv"
            existingFile = os.path.isfile(file_path)
            mode = "a" if existingFile else "w"
            with open(file_path, mode, newline='') as csvfile:
                writer = csv.writer(csvfile)
                if not existingFile:
                    writer.writerow(NamesCol)
                writer.writerow(attendance)
            sound = pyttsx3.init()
            sound.say("Attendance Marked")
            sound.runAndWait()
            # Reset timer after marking attendance
            timer_start, timer_stopped, timer_stopped_value, recognized_once, prediction_buffer = reset_timer()
            no_face_counter = 0
        elif attendance is not None and final_label == "Unknown":
            sound = pyttsx3.init()
            sound.say("Unknown person. Attendance not marked.")
            sound.runAndWait()
        else:
            sound = pyttsx3.init()
            sound.say("No face detected.")
            sound.runAndWait()

    if waitTime == ord('q'):
        break

vidCapt.release()
cv2.destroyAllWindows()