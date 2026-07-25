from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers


def build_hybrid_model(
    vocabulary_size: int,
    sequence_length: int = 300,
    embedding_dim: int = 128,
    conv_filters: int = 128,
    lstm_units: int = 128,
    dense_units: int = 64,
    learning_rate: float = 1e-3,
) -> Model:
    tokens = layers.Input(
        shape=(sequence_length,),
        dtype="int32",
        name="tokens",
    )
    nb_probabilities = layers.Input(
        shape=(2,),
        dtype="float32",
        name="nb_probabilities",
    )

    x = layers.Embedding(
        input_dim=vocabulary_size,
        output_dim=embedding_dim,
        name="embedding",
    )(tokens)
    x = layers.Conv1D(
        filters=conv_filters,
        kernel_size=5,
        padding="same",
        activation="relu",
        name="conv1d",
    )(x)
    x = layers.SpatialDropout1D(0.25, name="spatial_dropout")(x)
    x = layers.LSTM(lstm_units, name="lstm")(x)
    x = layers.Dense(dense_units, activation="relu", name="neural_dense")(x)

    merged = layers.Concatenate(name="hybrid_fusion")([x, nb_probabilities])
    merged = layers.Dropout(0.40, name="fusion_dropout")(merged)
    merged = layers.Dense(32, activation="relu", name="fusion_dense")(merged)
    output = layers.Dense(2, activation="softmax", name="sentiment")(merged)

    model = Model(
        inputs={
            "tokens": tokens,
            "nb_probabilities": nb_probabilities,
        },
        outputs=output,
        name="hybrid_nb_conv1d_lstm",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
