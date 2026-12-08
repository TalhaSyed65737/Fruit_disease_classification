import json
from pathlib import Path
import numpy as np
import streamlit as st
import yaml
from PIL import Image
from tensorflow import keras

CFG = yaml.safe_load(open("configs/config.yaml"))
SIZE = CFG.get("img_size", 224)
MODEL_PATH = Path(CFG.get("model_path", "artifacts/model.keras"))


@st.cache_resource
def load():
    model = keras.models.load_model(MODEL_PATH)
    names = json.load(open(MODEL_PATH.parent / "class_names.json"))
    return model, names


st.title("Fruit Disease Classifier")
model, class_names = load()

file = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    arr = np.expand_dims(np.array(img.resize((SIZE, SIZE)), dtype="float32"), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = int(np.argmax(probs))
    st.success(f"{class_names[top]} ({probs[top]*100:.1f}%)")
    st.bar_chart({n: float(p) for n, p in zip(class_names, probs)})