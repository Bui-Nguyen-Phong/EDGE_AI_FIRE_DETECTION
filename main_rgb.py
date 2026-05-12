import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =========================
# CONFIG
# =========================
IMG_SIZE = (240, 240)
BATCH_SIZE = 32
DATASET_PATH = "dataset_rgb"

# =========================
# LOAD DATASET
# =========================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False   # 🔥 QUAN TRỌNG
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =========================
# MODEL
# =========================
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(240, 240, 3)),

    layers.Conv2D(16, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),

    layers.Conv2D(32, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),

    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN
# =========================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

# =========================
# SAVE MODEL
# =========================
model.save("fire_detection_rgb_240x240.h5")

# =========================
# EVALUATION (FIX CHUẨN)
# =========================
y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images)

    y_true.extend(labels.numpy())
    y_pred.extend((preds > 0.5).astype(int).reshape(-1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# =========================
# METRICS
# =========================
acc = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("\n===== Evaluation Metrics =====")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)