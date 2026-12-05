
import cv2
import json
import numpy as np
import tensorflow as tf
from collections import deque

# ----------------------------------
# 1. Load model and class names
# ----------------------------------
model = tf.keras.models.load_model(
    "model/signbridge.keras"
)

with open("model/class_names.json", "r") as file:
    class_names = json.load(file)

# ----------------------------------
# 2. Settings
# ----------------------------------
IMG_SIZE = 160
CONFIDENCE_THRESHOLD = 0.65
HISTORY_SIZE = 10

FLIP_CAMERA = True
BOX_SIZE = 280

# Store probability vectors
prediction_history = deque(maxlen=HISTORY_SIZE)

stable_prediction = "Unknown"
confidence = 0.0
sentence = ""
top_predictions = []

# ----------------------------------
# 3. Initialize camera
# ----------------------------------
camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Camera not available")


# ----------------------------------
# 4. Add a prediction to text
# ----------------------------------
def add_prediction(label):
    global sentence

    if label.lower() == "space":
        sentence += " "

    elif label.lower() == "del":
        sentence = sentence[:-1]

    elif label.lower() in ["unknown", "nothing"]:
        pass

    elif len(label) == 1 and label.isalpha():
        sentence += label.upper()


# ----------------------------------
# 5. Main camera loop
# ----------------------------------
while True:
    success, frame = camera.read()

    if not success:
        print("Failed to read camera")
        break

    # Flip preview and model input together
    if FLIP_CAMERA:
        frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    # Adjustable hand box
    box_size = min(BOX_SIZE, width - 20, height - 110)

    x1 = (width - box_size) // 2
    y1 = max(65, (height - box_size) // 2 - 20)
    x2 = x1 + box_size
    y2 = y1 + box_size

    # Crop the hand region
    hand_image = frame[y1:y2, x1:x2].copy()

    if hand_image.size > 0:

        # Convert BGR image to RGB
        hand_image = cv2.cvtColor(
            hand_image,
            cv2.COLOR_BGR2RGB
        )

        # Resize to training input size
        hand_image = cv2.resize(
            hand_image,
            (IMG_SIZE, IMG_SIZE)
        )

        # Keep pixel values in range 0-255.
        # The model already includes preprocessing.
        input_image = np.expand_dims(
            hand_image.astype(np.float32),
            axis=0
        )

        # Predict class probabilities
        probabilities = model.predict(
            input_image,
            verbose=0
        )[0]

        # ----------------------------------
        # 6. Smooth predictions
        # ----------------------------------

        # Save the latest probability vector
        prediction_history.append(probabilities)

        # Calculate average class probabilities
        average_probs = np.mean(
            np.array(prediction_history),
            axis=0
        )

        index = int(np.argmax(average_probs))
        confidence = float(average_probs[index])

        if confidence >= CONFIDENCE_THRESHOLD:
            stable_prediction = class_names[index]
        else:
            stable_prediction = "Unknown"

        # Find top 3 predictions
        top_indices = np.argsort(
            average_probs
        )[-3:][::-1]

        top_predictions = [
            (class_names[i], float(average_probs[i]))
            for i in top_indices
        ]

    # ----------------------------------
    # 7. Draw the interface
    # ----------------------------------
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Sign: {stable_prediction}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.1%}",
        (15, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    # Show camera orientation
    flip_status = "ON" if FLIP_CAMERA else "OFF"

    cv2.putText(
        frame,
        f"Camera Flip: {flip_status}",
        (15, height - 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1
    )

    # Display the top predictions
    top_text = "Top 3: " + " | ".join(
        f"{name}:{score:.0%}"
        for name, score in top_predictions
    )

    cv2.putText(
        frame,
        top_text[:75],
        (15, height - 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1
    )

    # Display recognized sentence
    display_sentence = sentence.replace(" ", "_")

    cv2.putText(
        frame,
        f"Text: {display_sentence[-32:]}",
        (15, height - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "S:Add H:Flip +/-:Box Space D:Del C:Clear Q:Quit",
        (15, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (255, 255, 255),
        1
    )

    cv2.imshow("SignBridge AI", frame)

    # ----------------------------------
    # 8. Keyboard controls
    # ----------------------------------
    key = cv2.waitKeyEx(30)

    if key != -1:
        key = key & 0xFF

    # Exit
    if key in [ord("q"), ord("Q"), 27]:
        break

    # Add the stable prediction
    elif key in [ord("s"), ord("S")]:
        add_prediction(stable_prediction)
        print("Text:", repr(sentence))

    # Add a space
    elif key == 32:
        sentence += " "

    # Delete one character
    elif key in [ord("d"), ord("D"), 8, 127]:
        sentence = sentence[:-1]

    # Clear text
    elif key in [ord("c"), ord("C")]:
        sentence = ""

    # Toggle camera orientation
    elif key in [ord("h"), ord("H")]:
        FLIP_CAMERA = not FLIP_CAMERA

        # Remove predictions from old orientation
        prediction_history.clear()
        stable_prediction = "Unknown"
        top_predictions = []
        confidence = 0.0

    # Increase hand box size
    elif key in [ord("+"), ord("=")]:
        BOX_SIZE = min(BOX_SIZE + 20, 380)
        prediction_history.clear()
        stable_prediction = "Unknown"

    # Decrease hand box size
    elif key in [ord("-"), ord("_")]:
        BOX_SIZE = max(BOX_SIZE - 20, 180)
        prediction_history.clear()
        stable_prediction = "Unknown"

# ----------------------------------
# 9. Release resources
# ----------------------------------
camera.release()
cv2.destroyAllWindows()

print("Final text:", repr(sentence))
