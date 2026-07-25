from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


def train_naive_bayes(
    train_texts,
    train_labels,
    max_features: int = 50000,
    ngram_range=(1, 2),
):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        sublinear_tf=True,
    )
    features = vectorizer.fit_transform(train_texts)

    model = MultinomialNB(alpha=0.1)
    model.fit(features, train_labels)

    return vectorizer, model


def predict_probabilities(vectorizer, model, texts):
    features = vectorizer.transform(texts)
    return model.predict_proba(features)


def save_naive_bayes(vectorizer, model, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.pkl")
    joblib.dump(model, output_dir / "naive_bayes.pkl")


def load_naive_bayes(tfidf_path: str | Path, model_path: str | Path):
    return joblib.load(tfidf_path), joblib.load(model_path)
