import cv2
import pickle
import numpy as np
import os
os.makedirs('data/baseline', exist_ok=True)  # baseline copy keeps its data in data/baseline/

faceCascade = cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
vidCapt = cv2.VideoCapture(0)

facesData = []
name = input("Enter Your Name: ")

i = 0
while True:
    ret, frame = vidCapt.read()
    if not ret:
        break

    blurred = cv2.GaussianBlur(frame, (3, 3), 0)
    colTrans = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    f = faceCascade.detectMultiScale(colTrans, scaleFactor=1.2, minNeighbors=8, minSize=(80, 80))

    for (x1, y1, w1, h1) in f:
        cropImage = frame[y1:y1+h1, x1:x1+w1, :]
        channels = cv2.split(cropImage)
        eq_channels = [cv2.equalizeHist(ch) for ch in channels]
        cropImage = cv2.merge(eq_channels)
        resizedImage = cv2.resize(cropImage, (50, 50))

        if len(facesData) < 100 and i % 5 == 0:
            facesData.append(resizedImage)

        i += 1
        cv2.putText(frame, f"Captured: {len(facesData)}/100", (30, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (50, 50, 255), 1)
        cv2.rectangle(frame, (x1, y1), (x1 + w1, y1 + h1), (88, 255, 50), 2)

    cv2.imshow("Registering Face - Press Q to quit", frame)
    waitTime = cv2.waitKey(1) & 0xff
    if waitTime == ord('q') or len(facesData) == 100:
        break

vidCapt.release()
cv2.destroyAllWindows()

if len(facesData) == 0:
    print("No face data captured. Exiting.")
    exit()

facesData = np.asarray(facesData)
facesData = facesData.reshape(len(facesData), -1)

actual_count = len(facesData)

if 'names.pkl' not in os.listdir('data/baseline/'):
    names = [name] * actual_count
    with open('data/baseline/names.pkl', 'wb') as f:
        pickle.dump(names, f)
else:
    with open('data/baseline/names.pkl', 'rb') as f:
        names = pickle.load(f)
    names = names + [name] * actual_count
    with open('data/baseline/names.pkl', 'wb') as f:
        pickle.dump(names, f)

if 'facesData.pkl' not in os.listdir('data/baseline/'):
    with open('data/baseline/facesData.pkl', 'wb') as f:
        pickle.dump(facesData, f)
else:
    with open('data/baseline/facesData.pkl', 'rb') as f:
        faces = pickle.load(f)
    faces = np.append(faces, facesData, axis=0)
    with open('data/baseline/facesData.pkl', 'wb') as f:
        pickle.dump(faces, f)

print(f"Successfully saved {actual_count} face samples for {name}.")