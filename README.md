# Human Activity Recognition (HAR) using CNN + LSTM + Pose Estimation

## 📌 Project Overview
This project implements a real-time Human Activity Recognition (HAR) system using
MediaPipe Pose Estimation and Deep Learning (CNN + LSTM).
The system classifies human activities from live video or images using skeletal keypoints.

## 🚀 Activities Detected
- Walking
- Sitting
- Running
- Fighting
- Falling

## 🧠 Methodology
1. Pose keypoints extraction using MediaPipe Pose
2. Temporal sequence generation
3. CNN + LSTM based deep learning model
4. Real-time webcam inference using OpenCV

## 🛠️ Technology Stack
- Python
- TensorFlow / Keras
- MediaPipe
- OpenCV
- NumPy
- Scikit-learn

## 📂 Project Structure
HAR-Project/
│── dataset/
│── pose_data/
│── models/
│── extract_pose.py
│── create_dataset.py
│── train_lstm.py
│── test_model.py
│── real_time.py