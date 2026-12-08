import io
import json
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from tensorflow import keras

CFG = yaml.safe_load(open("configs/config.yaml"))
SIZE = CFG.get("img_size", 224)
MODEL_PATH = Path(CFG.get("model_path", "artifacts/model.keras"))

model = keras.models.load_model(MODEL_PATH)
class_names = json.load(open(MODEL_PATH.parent / "class_names.json"))

app = FastAPI(title="Guava Disease API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="That file is not a valid image.")

    arr = np.expand_dims(np.array(img.resize((SIZE, SIZE)), dtype="float32"), 0)
    probs = model.predict(arr, verbose=0)[0].tolist()
    ranked = sorted(zip(class_names, probs), key=lambda x: -x[1])

    return {
        "label": ranked[0][0],
        "confidence": ranked[0][1],
        "scores": [{"label": l, "score": s} for l, s in ranked],
    }