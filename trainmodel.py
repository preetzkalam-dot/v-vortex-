import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

# ==============================
# LOAD DATASET
# ==============================

dataset = image_dataset_from_directory(
    "dataset",
    image_size=(224, 224),
    batch_size=16,
    label_mode="int",
    validation_split=0.2,
    subset="training",
    seed=42
)

val_dataset = image_dataset_from_directory(
    "dataset",
    image_size=(224, 224),
    batch_size=16,
    label_mode="int",
    validation_split=0.2,
    subset="validation",
    seed=42
)

class_names = dataset.class_names
print("Classes:", class_names)

# ==============================
# DATA AUGMENTATION
# ==============================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# ==============================
# BUILD MODEL
# ==============================

model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
])

# ==============================
# COMPILE (with real metrics)
# ==============================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

# ==============================
# TRAIN
# ==============================

history = model.fit(
    dataset,
    validation_data=val_dataset,
    epochs=10
)

# ==============================
# FINAL METRICS
# ==============================

val_acc = history.history["val_accuracy"][-1]
val_prec = history.history["val_precision"][-1]
val_rec = history.history["val_recall"][-1]

print("\n===== FINAL MODEL PERFORMANCE =====")
print(f"Validation Accuracy : {val_acc:.4f}")
print(f"Validation Precision: {val_prec:.4f}")
print(f"Validation Recall   : {val_rec:.4f}")

# ==============================
# SAVE MODEL
# ==============================

model.save("artifact_model.h5")
print("\nModel saved as artifact_model.h5")
