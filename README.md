# Guava Disease Classification

An end-to-end computer vision project that detects diseases in guava fruit from a single photo. A MobileNetV2 model, fine-tuned with transfer learning in TensorFlow/Keras, is served through a FastAPI backend and a React + Tailwind CSS web interface.

![Demo](docs/demo.png)

## Highlights

- Transfer learning on MobileNetV2 (ImageNet weights), trained on a CPU in a few minutes
- **95% accuracy on a held-out test set of 382 images** (96.6% on validation)
- Data augmentation (flip, rotation, zoom) and early stopping
- Per-class evaluation report and confusion matrix
- Two interfaces: a Streamlit prototype and a React + Tailwind web app backed by a REST API
- Hyperparameters and paths are set in one YAML file

## Results

| Split      | Accuracy |
|------------|----------|
| Validation | 96.6%    |
| Test       | 95.0%    |

Per-class results on the test set:

| Class         | Precision | Recall | F1   | Images |
|---------------|-----------|--------|------|--------|
| Anthracnose   | 0.96      | 0.99   | 0.98 | 156    |
| fruit_fly     | 0.99      | 0.88   | 0.93 | 132    |
| healthy_guava | 0.89      | 0.99   | 0.94 | 94     |

The model is weakest on fruit fly damage (recall 0.88), where some images are missed. Improving this is the main goal for future work.

![Confusion matrix](docs/confusion_matrix.png)

## Tech stack

| Area       | Tools                             |
|------------|-----------------------------------|
| Model      | TensorFlow, Keras, MobileNetV2    |
| Evaluation | scikit-learn, Matplotlib, Seaborn |
| Backend    | FastAPI, Uvicorn, Pillow          |
| Frontend   | React, Vite, Tailwind CSS         |
| Prototype  | Streamlit                         |

## Dataset

The project uses a guava disease image dataset with three classes (`Anthracnose`, `fruit_fly`, `healthy_guava`), split into train, validation and test folders with one subfolder per class:

```
server/data/raw/
├── train/
│   ├── Anthracnose/
│   ├── fruit_fly/
│   └── healthy_guava/
├── val/
└── test/
```

Dataset source: _add the Kaggle link here_.

## Model

1. A MobileNetV2 base pre-trained on ImageNet, with its weights frozen
2. Augmentation layers: random horizontal flip, rotation (up to ±36°) and zoom (±10%)
3. Global average pooling, dropout (0.3), and a softmax classification head
4. Adam optimizer (learning rate 1e-3) with sparse categorical cross-entropy
5. Early stopping on validation loss (patience 3), restoring the best weights

Images are resized to 160×160 and trained in batches of 32 for 5 epochs.

## Project structure

```
.
├── server/
│   ├── api.py                  # FastAPI inference server
│   ├── app/app.py              # Streamlit prototype
│   ├── configs/config.yaml     # Paths and hyperparameters
│   ├── src/
│   │   ├── training/train.py
│   │   └── evaluation/evaluate.py
│   ├── artifacts/              # Saved model, class names, confusion matrix
│   └── requirements.txt
├── client/                     # React + Tailwind web app
└── README.md
```

## Getting started

### 1. Install the backend

```bash
cd server
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

### 2. Configure

Edit `server/configs/config.yaml`:

```yaml
train_dir: data/raw/train
val_dir: data/raw/val
test_dir: data/raw/test
img_size: 160
batch_size: 32
epochs: 5
model_path: artifacts/model.keras
```

### 3. Train and evaluate

Run these from the `server` folder:

```bash
python -m src.training.train --config configs/config.yaml
python -m src.evaluation.evaluate --config configs/config.yaml
```

Training curves can be viewed with `tensorboard --logdir tensorboard`.

### 4. Run the web app

Terminal 1, the API (from `server`):

```bash
python -m uvicorn api:app --port 8000
```

Terminal 2, the frontend (Node 20.19+ or 22.12+):

```bash
cd client
npm install
npm run dev
```

Open `http://localhost:5173`, upload a guava photo, and select **Analyze image**.

To use the Streamlit prototype instead, run this from `server`:

```bash
streamlit run app/app.py
```

## API

`POST /predict` accepts an image file (multipart form field `file`) and returns the predicted class and the score for every class. Example response, rounded for readability:

```json
{
  "label": "Anthracnose",
  "confidence": 0.98,
  "scores": [
    { "label": "Anthracnose", "score": 0.98 },
    { "label": "fruit_fly", "score": 0.02 },
    { "label": "healthy_guava", "score": 0.00 }
  ]
}
```

Interactive API docs are available at `http://localhost:8000/docs` while the server is running.

## Future work

- Improve fruit fly recall with fine-tuning, class-weighted loss, or more training examples
- Fine-tune the top layers of the base model for further accuracy gains
- Compare against EfficientNet and other backbones
- Add Grad-CAM heatmaps to show which regions drive each prediction
- Export to TensorFlow Lite for on-device use

## Acknowledgements
The initial project structure was adapted from [M-Abbas1/Fruit-Disease-Classification-and-Streamlit-App](https://github.com/M-Abbas1/Fruit-Disease-Classification-and-Streamlit-App) (MIT License).