import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

SEQ_LEN = 50
FEATURE_DIM = 132   # update if adding hands/face
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
X = np.load("features.npy")
y = np.load("labels.npy")
classes = np.load("classes.npy", allow_pickle=True)

print("Classes:", classes)
print("Dataset:", X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model
inputs = tf.keras.Input(shape=(SEQ_LEN, FEATURE_DIM))

x = tf.keras.layers.LSTM(128, return_sequences=True)(inputs)
x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.LSTM(64, return_sequences=True)(x)
x = tf.keras.layers.Dropout(0.35)(x)

x = tf.keras.layers.LSTM(32)(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(len(classes), activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=7, factor=0.5)
]

model.fit(
    X_train, y_train,
    epochs=120,
    batch_size=8,
    validation_data=(X_test, y_test),
    callbacks=callbacks
)

model.save(os.path.join(MODEL_DIR, "activity_model.keras"))
print("✔ Model saved")
