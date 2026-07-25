from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data import load_imdb_csv, make_neural_dataset
from src.naive_bayes import load_naive_bayes, predict_probabilities
from src.utils import ensure_directory, load_vectorizer, save_json


CLASS_NAMES = ["negative", "positive"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the hybrid sentiment model.")
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vectorizer-path", required=True)
    parser.add_argument("--nb-model-path", required=True)
    parser.add_argument("--tfidf-path", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    output_dir = ensure_directory(args.output_dir or model_path.parent)

    _, _, test_df = load_imdb_csv(
        args.csv_path,
        test_size=0.5,
        validation_size=0.1,
        seed=args.seed,
    )

    vectorizer = load_vectorizer(args.vectorizer_path)
    tfidf, nb_model = load_naive_bayes(args.tfidf_path, args.nb_model_path)
    nb_probabilities = predict_probabilities(tfidf, nb_model, test_df["review"])

    test_ds = make_neural_dataset(
        test_df["review"],
        test_df["label"],
        vectorizer,
        nb_probabilities,
        args.batch_size,
        False,
        args.seed,
    )

    model = tf.keras.models.load_model(model_path)
    evaluation = model.evaluate(test_ds, return_dict=True)

    probabilities = model.predict(test_ds)
    predictions = np.argmax(probabilities, axis=1)
    labels = test_df["label"].to_numpy()

    cm = confusion_matrix(labels, predictions)
    report = classification_report(
        labels,
        predictions,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    save_json(
        {
            **{key: float(value) for key, value in evaluation.items()},
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        },
        output_dir / "evaluation.json",
    )

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], CLASS_NAMES)
    plt.yticks([0, 1], CLASS_NAMES)

    for row in range(2):
        for col in range(2):
            plt.text(col, row, str(cm[row, col]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
