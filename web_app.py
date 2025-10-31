import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("lung_cancer_cnn_model.h5")

model = load_model()

st.title("🫁 Lung Cancer Detection (CNN Model)")
st.write("Upload one or more lung CT scans to classify them as **Benign** or **Malignant**.")

uploaded_files = st.file_uploader(
    "Choose one or more images...", type=["jpg", "jpeg", "png"], accept_multiple_files=True
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        img = Image.open(uploaded_file).convert("RGB")  # Ensure 3-channel RGB
        st.image(img, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)

        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array)[0][0]
        label = "🩸 Malignant (Cancer Detected)" if pred >= 0.5 else "✅ Benign (No Cancer)"
        confidence = pred if pred >= 0.5 else 1 - pred

        st.subheader(f"Prediction for {uploaded_file.name}: {label}")
        st.write(f"Confidence: {confidence*100:.2f}%")
        st.markdown("---")
