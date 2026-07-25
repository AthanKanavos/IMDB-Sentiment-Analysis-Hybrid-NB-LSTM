from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf

from src.naive_bayes import load_naive_bayes, predict_probabilities
from src.utils import load_vectorizer


CLASS_NAMES = ["negative", "positive"]


def parse_args():
    parser = argparse.ArgumentParser(description="Predict sentiment for one review.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vectorizer-path", required=True)
    parser.add_argument("--nb-model-path", required=True)
    parser.add_argument("--tfidf-path", required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    vectorizer = load_vectorizer(args.vectorizer_path)
    tfidf, nb_model = load_naive_bayes(args.tfidf_path, args.nb_model_path)
    model = tf.keras.models.load_model(args.model_path)

    nb_probabilities = predict_probabilities(tfidf, nb_model, [args.text])
    tokens = vectorizer(tf.constant([args.text])).numpy().astype("int32")

    probabilities = model.predict(
        {
            "tokens": tokens,
            "nb_probabilities": nb_probabilities.astype("float32"),
        },
        verbose=0,
    )[0]

    predicted_index = int(np.argmax(probabilities))
    print(f"Predicted sentiment: {CLASS_NAMES[predicted_index]}")
    print(f"Confidence: {probabilities[predicted_index]:.4f}")


if __name__ == "__main__":
    main()
