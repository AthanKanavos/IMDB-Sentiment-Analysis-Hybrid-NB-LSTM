from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


LABEL_MAP = {"negative": 0, "positive": 1}


def load_imdb_csv(
    csv_path: str | Path,
    test_size: float = 0.5,
    validation_size: float = 0.1,
    seed: int = 42,
):
    dataframe = pd.read_csv(csv_path)

    required = {"review", "sentiment"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    dataframe = dataframe.dropna(subset=["review", "sentiment"]).copy()
    dataframe["review"] = dataframe["review"].astype(str)
    dataframe["label"] = dataframe["sentiment"].str.lower().map(LABEL_MAP)

    if dataframe["label"].isna().any():
        invalid = sorted(dataframe.loc[dataframe["label"].isna(), "sentiment"].unique())
        raise ValueError(f"Unsupported sentiment labels: {invalid}")

    train_df, test_df = train_test_split(
        dataframe,
        test_size=test_size,
        random_state=seed,
        stratify=dataframe["label"],
    )

    relative_val_size = validation_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_text_vectorizer(
    texts,
    max_tokens: int = 30000,
    sequence_length: int = 300,
) -> tf.keras.layers.TextVectorization:
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize="lower_and_strip_punctuation",
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(texts).batch(256))
    return vectorizer


def make_neural_dataset(
    texts,
    labels,
    vectorizer: tf.keras.layers.TextVectorization,
    nb_probabilities: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
):
    text_sequences = vectorizer(tf.constant(texts)).numpy().astype("int32")
    labels = np.asarray(labels, dtype="int32")
    nb_probabilities = np.asarray(nb_probabilities, dtype="float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            {
                "tokens": text_sequences,
                "nb_probabilities": nb_probabilities,
            },
            labels,
        )
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(labels),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
