
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# -----------------------------
# 1. Load model and class names
# -----------------------------
model = tf.keras.models.load_model(
    "model/signbridge.keras"
)

with open("model/class_names.json") as file:
    class_names = json.load(file)

with open("model/history.json") as file:
    history = json.load(file)

# -----------------------------
# 2. Plot training results
# -----------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history["accuracy"], label="Training")
plt.plot(history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history["loss"], label="Training")
plt.plot(history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# -----------------------------
# 3. Reload validation dataset
# -----------------------------
val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/asl_alphabet_train",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(160, 160),
    batch_size=32,
    shuffle=True
)

# -----------------------------
# 4. Predict validation images
# -----------------------------
y_true = []
y_pred = []

for images, labels in val_data:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

# -----------------------------
# 5. Print classification report
# -----------------------------
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# -----------------------------
# 6. Display confusion matrix
# -----------------------------
fig, ax = plt.subplots(figsize=(13, 13))

ConfusionMatrixDisplay.from_predictions(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    display_labels=class_names,
    xticks_rotation=90,
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
