# create_dataset.py
import os
import numpy as np

POSE_DIR = "pose_data"
SEQ_LEN = 50
FEATURE_DIM = 33 * 4

X, y = [], []
classes = []

# Collect class names
for file in os.listdir(POSE_DIR):
    if file.endswith(".npy"):
        label = file.split("_")[0]
        if label not in classes:
            classes.append(label)

classes = sorted(classes)
print("Detected classes:", classes)

for file in os.listdir(POSE_DIR):
    if not file.endswith(".npy"):
        continue

    label = file.split("_")[0]
    label_id = classes.index(label)

    seq = np.load(os.path.join(POSE_DIR, file))

    # Normalize
    seq = (seq - np.mean(seq)) / (np.std(seq) + 1e-6)

    # Pad or trim to SEQ_LEN
    if len(seq) >= SEQ_LEN:
        seq = seq[:SEQ_LEN]
    else:
        pad = np.zeros((SEQ_LEN - len(seq), FEATURE_DIM))
        seq = np.vstack([seq, pad])

    X.append(seq)
    y.append(label_id)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)
classes = np.array(classes)

np.save("features.npy", X)
np.save("labels.npy", y)
np.save("classes.npy", classes)

print("✔ Dataset created.")
print("X:", X.shape, "y:", y.shape)
