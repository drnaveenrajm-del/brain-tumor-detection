from pathlib import Path
import sys
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from config import MODEL_PATH, IMG_SIZE, CLASS_NAMES
from utils import preprocess_image

st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠")
st.title("🧠 Brain Tumor Detection and Classification")
st.write("Upload an MRI image to classify it.")

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return load_model(MODEL_PATH)

model = get_model()

if model is None:
    st.error("Model file not found. Train the model and add models/brain_tumor_model.keras.")
else:
    uploaded = st.file_uploader("Upload MRI image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded MRI", use_container_width=True)

        if st.button("Predict", type="primary"):
            probabilities = model.predict(preprocess_image(image, IMG_SIZE), verbose=0)[0]
            index = int(np.argmax(probabilities))
            confidence = float(probabilities[index] * 100)

            names = {
                "glioma": "Glioma",
                "meningioma": "Meningioma",
                "notumor": "No Tumor",
                "pituitary": "Pituitary Tumor"
            }

            st.success(f"Prediction: {names[CLASS_NAMES[index]]}")
            st.info(f"Confidence: {confidence:.2f}%")

            for name, probability in zip(CLASS_NAMES, probabilities):
                st.progress(float(probability), text=f"{names[name]}: {probability*100:.2f}%")

st.caption("Academic project only. Not for clinical diagnosis.")