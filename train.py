
import os
import json
import shutil
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------------
# 1. Project settings
# ----------------------------------
DATASET_PATH = "dataset/asl_alphabet_train"
MODEL_DIR = "model"

FINAL_MODEL = "model/signbridge.keras"
STAGE1_MODEL = "model/stage1.keras"
STAGE2_MODEL = "model/stage2.keras"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42

INITIAL_EPOCHS = 6
FINE_TUNE_EPOCHS = 8
FINE_TUNE_LAYERS = 35

os.makedirs(MODEL_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

# ----------------------------------
# 2. Load the dataset
# ----------------------------------
train_data, val_data = (
    tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        validation_split=0.2,
        subset="both",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )
)

class_names = train_data.class_names
num_classes = len(class_names)

print("Classes:", class_names)
print("Total classes:", num_classes)

# Save the class order for camera.py
with open("model/class_names.json", "w") as file:
    json.dump(class_names, file, indent=2)

# Improve dataset loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)

# ----------------------------------
# 3. Data augmentation
# ----------------------------------
# These transformations run during training only.
augmentation = tf.keras.Sequential([
    # Support left and right hand orientations
    layers.RandomFlip("horizontal"),

    # Simulate slightly different hand angles
    layers.RandomRotation(0.07),

    # Simulate different hand distances
    layers.RandomZoom(0.12),

    # Simulate changes in hand position
    layers.RandomTranslation(0.08, 0.08),

    # Simulate camera lighting differences
    layers.RandomBrightness(
        factor=0.15,
        value_range=(0, 255)
    ),

    # Simulate different contrast conditions
    layers.RandomContrast(0.15)

], name="data_augmentation")

# ----------------------------------
# 4. Load pretrained MobileNetV2
# ----------------------------------
base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

# ----------------------------------
# 5. Build the model
# ----------------------------------
inputs = layers.Input(shape=(160, 160, 3))

# Apply augmentation
x = augmentation(inputs)

# Normalize from [0, 255] to [-1, 1]
x = preprocess_input(x)

# Extract image features
x = base_model(x, training=False)

# Classification head
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.35)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = Model(inputs, outputs)

# ----------------------------------
# 6. First training stage
# ----------------------------------
print("\nSTAGE 1: Feature Extraction")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_stage1 = [
    tf.keras.callbacks.ModelCheckpoint(
        STAGE1_MODEL,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=INITIAL_EPOCHS,
    callbacks=callbacks_stage1
)

# ----------------------------------
# 7. Fine-tuning stage
# ----------------------------------
print("\nSTAGE 2: Fine-tuning")

# Restore the best first-stage model
model = tf.keras.models.load_model(STAGE1_MODEL)

# Find the pretrained backbone
base_model = model.get_layer("mobilenetv2_1.00_160")

# Unfreeze the backbone
base_model.trainable = True

# Freeze all layers except the last ones
for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# Recompile after modifying trainable layers
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        STAGE2_MODEL,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )
]

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks_stage2
)

# ----------------------------------
# 8. Compare the two training stages
# ----------------------------------
print("\nComparing the best models...")

model1 = tf.keras.models.load_model(STAGE1_MODEL)
model2 = tf.keras.models.load_model(STAGE2_MODEL)

_, accuracy1 = model1.evaluate(
    val_data, verbose=0
)

_, accuracy2 = model2.evaluate(
    val_data, verbose=0
)

print(f"Stage 1 accuracy: {accuracy1:.2%}")
print(f"Stage 2 accuracy: {accuracy2:.2%}")

if accuracy2 >= accuracy1:
    best_path = STAGE2_MODEL
    print("Fine-tuned model selected!")
else:
    best_path = STAGE1_MODEL
    print("First-stage model selected!")

# ----------------------------------
# 9. Save the final model
# ----------------------------------
shutil.copy2(best_path, FINAL_MODEL)

# Combine training history
full_history = {}

for metric in history1.history:
    full_history[metric] = (
        history1.history[metric]
        + history2.history.get(metric, [])
    )

with open("model/history.json", "w") as file:
    json.dump(full_history, file, indent=2)

# Remove temporary model checkpoints
os.remove(STAGE1_MODEL)
os.remove(STAGE2_MODEL)

print("\nTraining completed successfully!")
print("Final model:", FINAL_MODEL)
print("Classes:", num_classes)
