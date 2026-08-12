"""Evaluate a trained expression classifier.

Usage:
    python -m src.evaluate models/fer_best.h5 data/fer2013/test
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .data import get_generator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("test_dir")
    parser.add_argument("--cm-out", default="confusion_matrix.png")
    args = parser.parse_args()

    # shuffle=False keeps predictions aligned with generator.classes.
    test_gen = get_generator(args.test_dir, augment=False, shuffle=False)
    class_names = list(test_gen.class_indices.keys())

    model = tf.keras.models.load_model(args.model_path)
    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"\nTest accuracy: {acc:.4f}  |  Test loss: {loss:.4f}")

    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(args.cm_out, dpi=150)
    print(f"Saved confusion matrix to {args.cm_out}")


if __name__ == "__main__":
    main()
