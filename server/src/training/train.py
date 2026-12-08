import argparse, json
from pathlib import Path
import yaml
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    size = cfg.get("img_size", 224)
    bs = cfg.get("batch_size", 32)
    epochs = cfg.get("epochs", 10)
    model_path = Path(cfg.get("model_path", "artifacts/model.keras"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    common = dict(image_size=(size, size), batch_size=bs)
    train_ds = keras.utils.image_dataset_from_directory(
        cfg["train_dir"], shuffle=True, seed=42, **common)
    val_ds = keras.utils.image_dataset_from_directory(
        cfg["val_dir"], shuffle=False, **common)

    class_names = train_ds.class_names
    json.dump(class_names, open(model_path.parent / "class_names.json", "w"))
    print("Classes:", class_names)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    base = keras.applications.MobileNetV2(
        input_shape=(size, size, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = keras.Input((size, size, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 preprocessing
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)
    model = keras.Model(inputs, outputs)

    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              callbacks=[
                  keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                  keras.callbacks.TensorBoard("tensorboard"),
              ])
    model.save(model_path)
    print("Saved to", model_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    main(p.parse_args().config)