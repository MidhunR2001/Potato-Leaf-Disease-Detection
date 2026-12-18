import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

# Download and load trained model
@st.cache_resource
def load_potato_model():

    model_path = hf_hub_download(
        repo_id="Midhunramesh/potato-leaf-disease-model",
        filename="potato_disease_model.h5"
    )

    model = tf.keras.models.load_model(model_path)

    return model


model = load_potato_model()

# Class names
class_names = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

# Streamlit application
st.title("🥔 Potato Leaf Disease Detection")

st.write("Upload a potato leaf image to detect disease.")

uploaded_file = st.file_uploader(
    "Choose a potato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Potato Leaf")

    img = image.resize((224, 224))

    img_array = np.array(img) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    st.success(f"Predicted Disease: {predicted_class}")

    st.write(f"Confidence: {confidence:.2f}%")