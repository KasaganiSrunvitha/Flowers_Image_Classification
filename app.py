import streamlit as st
import pickle
import numpy as np
from PIL import Image

# ==========================
# Load Saved Pipeline
# ==========================
@st.cache_resource
def load_pipeline():
    with open("svm_pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    return pipeline

pipeline = load_pipeline()

# ==========================
# Streamlit App
# ==========================
st.title("🖼️ Image Classification App")
st.write("Upload an image and let the trained model predict its class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image (resize + flatten)
    img_resized = image.resize((64, 64))   # ✅ must match training size
    img_array = np.array(img_resized).flatten().reshape(1, -1)

    # Prediction
    prediction = pipeline.predict(img_array)
    st.success(f"✅ Predicted Label: **{prediction[0]}**")
