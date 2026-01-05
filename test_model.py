# test_model.py
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report

X = np.load("features.npy")
y = np.load("labels.npy")
classes = np.load("classes.npy", allow_pickle=True)

model = load_model("models/activity_model.keras")

pred = model.predict(X)
y_pred = np.argmax(pred, axis=1)

print("Accuracy:", accuracy_score(y, y_pred))
print("\nClassification Report:\n")
print(classification_report(y, y_pred, target_names=classes))
