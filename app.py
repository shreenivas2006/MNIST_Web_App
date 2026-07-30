import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import cv2
from streamlit_drawable_canvas import st_canvas

# Load the trained model
model = load_model("mnist_mlp.h5")

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("✍️ Handwritten Digit Recognizer")
st.write("Draw a digit (0-9) and the model will predict it!")

# Canvas for drawing
canvas_result = st_canvas(
    fill_color="#000000",      # Black ink
    stroke_width=10,
    stroke_color="#FFFFFF",    # White digit
    background_color="#000000",# Black background
    height=200,
    width=200,
    drawing_mode="freedraw",
    key="canvas",
)

# Prediction
if canvas_result.image_data is not None:

    img = canvas_result.image_data.astype("uint8")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (28, 28))
    gray = gray / 255.0
    gray = gray.reshape(1, 28, 28)

    prediction = model.predict(gray)
    pred_label = np.argmax(prediction)

    st.success(f"### Predicted Digit: {pred_label}")
    st.bar_chart(prediction[0])