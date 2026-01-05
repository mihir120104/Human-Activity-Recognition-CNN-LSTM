# extract_pose.py
import os
import cv2
import numpy as np
import mediapipe as mp

DATA_DIR = "dataset"
OUTPUT_DIR = "pose_data"
SEQ_LEN_LIMIT = 200  # max frames to keep from videos

os.makedirs(OUTPUT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def extract_keypoints(results):
    if not results.pose_landmarks:
        return np.zeros(33 * 4, dtype=np.float32)
    lm = results.pose_landmarks.landmark
    return np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32).flatten()

for action in os.listdir(DATA_DIR):
    action_path = os.path.join(DATA_DIR, action)
    if not os.path.isdir(action_path):
        continue

    for file in os.listdir(action_path):
        file_path = os.path.join(action_path, file)

        # VIDEO CASE
        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            cap = cv2.VideoCapture(file_path)
            sequence = []

            with mp_pose.Pose(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as pose:

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = pose.process(rgb)

                    sequence.append(extract_keypoints(res))
                    if len(sequence) >= SEQ_LEN_LIMIT:
                        break

            cap.release()
            np.save(os.path.join(OUTPUT_DIR, f"{action}_{file.split('.')[0]}.npy"),
                    np.array(sequence, dtype=np.float32))
            print("[VIDEO DONE]", action, file)

        # IMAGE CASE
        elif file.lower().endswith((".jpg", ".jpeg", ".png")):
            img = cv2.imread(file_path)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            with mp_pose.Pose() as pose:
                res = pose.process(rgb)
                keypoints = extract_keypoints(res)

            np.save(os.path.join(OUTPUT_DIR, f"{action}_{file.split('.')[0]}.npy"),
                    np.array([keypoints], dtype=np.float32))   # 1-frame
            print("[IMAGE DONE]", action, file)

print("✔ Pose extraction completed.")
