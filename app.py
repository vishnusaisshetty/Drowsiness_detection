from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2
import os
import urllib.request
import bz2

# Model file
model_url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
model_bz2 = "shape_predictor_68_face_landmarks.dat.bz2"
shapePredictor = "shape_predictor_68_face_landmarks.dat"

# Download if missing
if not os.path.isfile(shapePredictor):
    print("[INFO] Model not found. Downloading...")
    urllib.request.urlretrieve(model_url, model_bz2)
    print("[INFO] Extracting model...")
    with bz2.BZ2File(model_bz2) as fr, open(shapePredictor, "wb") as fw:
        fw.write(fr.read())
    os.remove(model_bz2)
    print("[INFO] Model ready:", shapePredictor)

def eyeAspectRatio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

count = 0
earThresh = 0.3
earFrames = 48

cam = cv2.VideoCapture(0)
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(shapePredictor)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eyeAspectRatio(leftEye)
        rightEAR = eyeAspectRatio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 0, 255), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 0, 255), 1)

        if ear < earThresh:
            count += 1
            if count >= earFrames:
                cv2.putText(frame, "DROWSINESS DETECTED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                os.system("afplay /System/Library/Sounds/Ping.aiff")
        else:
            count = 0

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
