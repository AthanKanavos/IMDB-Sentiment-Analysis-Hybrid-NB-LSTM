from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from src.data import build_text_vectorizer, load_imdb_csv, make_neural_dataset
from src.models import build_hybrid_model
from src.naive_bayes import (
    predict_probabilities,
    save_naive_bayes,
    train_naive_bayes,
)
from src.utils import (
    ensure_directory,
    save_history,
    save_json,
    save_vectorizer,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the hybrid Naive Bayes and Conv1D-LSTM model."
    )
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--sequence-length", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_directory(args.output_dir)
    save_json(vars(args), output_dir / "config.json")

    train_df, val_df, test_df = load_imdb_csv(
        args.csv_path,
        test_size=0.5,
        validation_size=0.1,
        seed=args.seed,
    )

    tfidf, nb_model = train_naive_bayes(
        train_df["review"],
        train_df["label"],
    )
    save_naive_bayes(tfidf, nb_model, output_dir)

    train_nb = predict_probabilities(tfidf, nb_model, train_df["review"])
    val_nb = predict_probabilities(tfidf, nb_model, val_df["review"])
    test_nb = predict_probabilities(tfidf, nb_model, test_df["review"])

    vectorizer = build_text_vectorizer(
        train_df["review"],
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
    )
    save_vectorizer(vectorizer, output_dir / "text_vectorizer.pkl")

    train_ds = make_neural_dataset(
        train_df["review"],
        train_df["label"],
        vectorizer,
        train_nb,
        args.batch_size,
        True,
        args.seed,
    )
    val_ds = make_neural_dataset(
        val_df["review"],
        val_df["label"],
        vectorizer,
        val_nb,
        args.batch_size,
        False,
        args.seed,
    )
    test_ds = make_neural_dataset(
        test_df["review"],
        test_df["label"],
        vectorizer,
        test_nb,
        args.batch_size,
        False,
        args.seed,
    )

    vocabulary_size = len(vectorizer.get_vocabulary())
    model = build_hybrid_model(
        vocabulary_size=vocabulary_size,
        sequence_length=args.sequence_length,
        learning_rate=args.learning_rate,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            output_dir / "hybrid_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "training_log.csv"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    save_history(history, output_dir)

    results = model.evaluate(test_ds, return_dict=True)
    save_json(
        {key: float(value) for key, value in results.items()},
        output_dir / "test_metrics.json",
    )


if __name__ == "__main__":
    main()
