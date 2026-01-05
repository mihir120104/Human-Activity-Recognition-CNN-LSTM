import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model.keras")

actions = ["sit", "stand", "walk"]

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

sequence = []
SEQ_LEN = 30

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(img)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])

        sequence.append(keypoints)
        sequence = sequence[-SEQ_LEN:]

        if len(sequence) == SEQ_LEN:
            inp = np.expand_dims(sequence, axis=0)
            prediction = model.predict(inp)[0]
            action = actions[np.argmax(prediction)]

            cv2.putText(frame, f"Action: {action}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 3)
    cv2.imshow("HAR - Real Time", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
