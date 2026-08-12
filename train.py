"""Train the expression classifier on a directory-structured dataset.

Usage:
    python -m src.train data/fer2013/train data/fer2013/test --classes 7
"""

import argparse
import os

import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from .data import IMG_SIZE, get_generator
from .model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("train_dir")
    parser.add_argument("val_dir")
    parser.add_argument("--classes", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--model-out", default="models/fer_best.h5")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    train_gen = get_generator(args.train_dir, augment=True)
    val_gen = get_generator(args.val_dir, augment=False)

    model = build_model(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=args.classes
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(args.model_out, monitor="val_accuracy",
                        save_best_only=True, mode="max", verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_accuracy", factor=0.2, patience=3,
                          min_delta=1e-4, verbose=1),
    ]

    history = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
    )

    plt.figure(figsize=(10, 5))
    plt.plot(history.history["accuracy"], label="Train accuracy")
    plt.plot(history.history["val_accuracy"], label="Val accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    curves = os.path.splitext(args.model_out)[0] + "_curves.png"
    plt.savefig(curves, dpi=150)
    print(f"Saved best model to {args.model_out} and curves to {curves}")


if __name__ == "__main__":
    main()
