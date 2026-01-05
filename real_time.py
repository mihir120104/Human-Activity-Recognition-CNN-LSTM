# real_time.py
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model

SEQ_LEN = 50
FEATURE_DIM = 33 * 4

model = load_model("models/activity_model.keras")
classes = np.load("classes.npy", allow_pickle=True)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
seq = deque(maxlen=SEQ_LEN)

def extract_kp(res):
    if not res.pose_landmarks:
        return np.zeros(FEATURE_DIM, dtype=np.float32)
    lm = res.pose_landmarks.landmark
    return np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32).flatten()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    keypoints = extract_kp(res)
    seq.append(keypoints)

    if len(seq) == SEQ_LEN:
        inp = np.expand_dims(np.array(seq), axis=0)
        inp = (inp - np.mean(inp)) / (np.std(inp) + 1e-6)

        pred = model.predict(inp, verbose=0)[0]
        idx = np.argmax(pred)
        conf = pred[idx]

        cv2.putText(frame, f"{classes[idx]} {conf*100:.1f}%",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 2)

    cv2.imshow("HAR - Real Time", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
