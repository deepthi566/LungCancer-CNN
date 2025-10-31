import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import cv2

# -------------------------------
# 1️⃣ Load the trained model
# -------------------------------
model = tf.keras.models.load_model('lung_cancer_cnn_model.h5')

# -------------------------------
# 2️⃣ Define class labels
# -------------------------------
CLASS_NAMES = ['Benign', 'Malignant']  # {'benign': 0, 'malignant': 1}

# -------------------------------
# 3️⃣ Define prediction function
# -------------------------------
def predict_image(img_path):
    # Read image using OpenCV to handle transparency (RGBA) correctly
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

    # Handle images with 4 channels (RGBA)
    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Resize to 224x224 (same as training)
    img = cv2.resize(img, (224, 224))

    # Normalize pixel values
    img = img.astype('float32') / 255.0

    # Expand dimensions for model input
    img_array = np.expand_dims(img, axis=0)

    # Make prediction
    prob = model.predict(img_array)[0][0]

    # Convert to label and confidence
    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    confidence = prob if prob >= 0.5 else 1 - prob

    print("\n🩺 Prediction Result 🩺")
    print(f"Image: {img_path}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")

# -------------------------------
# 4️⃣ Test with a sample image
# -------------------------------
predict_image(r"dataset\test\benign\7 - Copy (2).png")
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import cv2

# -------------------------------
# 1️⃣ Load the trained model
# -------------------------------
model = tf.keras.models.load_model('lung_cancer_cnn_model.h5')

# -------------------------------
# 2️⃣ Define class labels
# -------------------------------
CLASS_NAMES = ['Benign', 'Malignant']  # {'benign': 0, 'malignant': 1}

# -------------------------------
# 3️⃣ Define prediction function
# -------------------------------
def predict_image(img_path):
    # Read image using OpenCV to handle transparency (RGBA) correctly
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

    # Handle images with 4 channels (RGBA)
    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # Resize to 224x224 (same as training)
    img = cv2.resize(img, (224, 224))

    # Normalize pixel values
    img = img.astype('float32') / 255.0

    # Expand dimensions for model input
    img_array = np.expand_dims(img, axis=0)

    # Make prediction
    prob = model.predict(img_array)[0][0]

    # Convert to label and confidence
    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    confidence = prob if prob >= 0.5 else 1 - prob

    print("\n🩺 Prediction Result 🩺")
    print(f"Image: {img_path}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")

# -------------------------------
# 4️⃣ Test with a sample image
# -------------------------------
predict_image(r"dataset\test\benign\7 - Copy (2).png")
