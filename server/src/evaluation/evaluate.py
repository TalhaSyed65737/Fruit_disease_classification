import argparse, json
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    size = cfg.get("img_size", 224)
    model_path = Path(cfg.get("model_path", "artifacts/model.keras"))
    class_names = json.load(open(model_path.parent / "class_names.json"))

    val_ds = keras.utils.image_dataset_from_directory(
        cfg["test_dir"], shuffle=False,
        image_size=(size, size), batch_size=cfg.get("batch_size", 32))
    model = keras.models.load_model(model_path)

    y_true, y_pred = [], []
    for images, labels in val_ds:  # single pass keeps labels and predictions aligned
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(model.predict(images, verbose=0), axis=1))

    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names,
                yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    out = model_path.parent / "confusion_matrix.png"
    plt.savefig(out)
    print("Saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    main(p.parse_args().config)