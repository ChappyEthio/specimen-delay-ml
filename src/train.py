"""Train a TensorFlow model that predicts whether a specimen will arrive late.

python -m src.train --features data/features --model models/late_model.keras
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.features import FEATURES


def load(path: str):
    df = pd.read_parquet(path)
    x = df[FEATURES].to_numpy(dtype="float32")
    y = df["late"].to_numpy(dtype="float32")
    return x, y


def build_model(x_train: np.ndarray) -> tf.keras.Model:
    norm = tf.keras.layers.Normalization()
    norm.adapt(x_train)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(x_train.shape[1],)),
            norm,
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            "accuracy",
        ],
    )
    return model


def train(features_dir: str, model_path: str, epochs: int = 20, seed: int = 42) -> dict:
    tf.keras.utils.set_random_seed(seed)
    x_train, y_train = load(f"{features_dir}/train")
    x_test, y_test = load(f"{features_dir}/test")

    model = build_model(x_train)
    model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=256,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
        verbose=2,
    )

    metrics = model.evaluate(x_test, y_test, return_dict=True, verbose=0)
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    metrics["late_rate_test"] = round(float(y_test.mean()), 4)
    metrics["test_rows"] = int(len(y_test))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    Path(model_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="data/features")
    p.add_argument("--model", default="models/late_model.keras")
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    metrics = train(args.features, args.model, args.epochs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
