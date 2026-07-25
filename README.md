# Advancing Sentiment Analysis of IMDB Movie Reviews with a Hybrid Multinomial Naive Bayes and LSTM Approach

TensorFlow/Keras and scikit-learn implementation of the methodology presented in the paper:

**Advancing Sentiment Analysis of IMDB Movie Reviews with a Hybrid Multinomial Naive Bayes and LSTM Approach**

This repository accompanies the associated publication and provides a practical implementation of:

- Multinomial Naive Bayes
- Conv1D-LSTM sentiment classification
- A hybrid fusion model combining Naive Bayes probabilities with neural features

## Task

Binary sentiment classification of IMDB movie reviews:

- `negative`
- `positive`

## Dataset

The paper uses the IMDB Dataset of 50K Movie Reviews:

```text
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
```

The publication reports:

- 50,000 reviews
- 25,000 training reviews
- 25,000 testing reviews
- balanced positive and negative classes

Expected CSV format:

```text
review,sentiment
"This movie was excellent...",positive
"This movie was disappointing...",negative
```

## Proposed Neural Architecture

```text
Embedding
→ Conv1D
→ SpatialDropout1D
→ LSTM
→ Dense
→ Softmax
```

## Hybrid Integration

The implementation trains:

1. A TF-IDF + Multinomial Naive Bayes classifier
2. A Conv1D-LSTM neural model
3. A hybrid fusion model that combines:
   - the neural text representation
   - Naive Bayes class probabilities

## Implementation Details

- Vocabulary size: `30,000`
- Maximum sequence length: `300`
- Embedding dimension: `128`
- Conv1D filters: `128`
- Kernel size: `5`
- LSTM units: `128`
- Dense units: `64`
- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Default epochs: `5`
- Early stopping
- Model checkpointing
- Random seed: `42`

## Project Structure

```text
IMDB-Sentiment-Analysis-Hybrid-NB-LSTM/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── .gitignore
├── outputs/
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    ├── naive_bayes.py
    └── utils.py
```

## Installation

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Training

```bash
python train.py \
  --csv-path "path/to/IMDB Dataset.csv" \
  --batch-size 128 \
  --epochs 5
```

The paper evaluates batch sizes:

```text
16, 32, 64, 128, 256, 512, 1024, 2048, 4096
```

## Evaluation

```bash
python evaluate.py \
  --csv-path "path/to/IMDB Dataset.csv" \
  --model-path "outputs/hybrid_model.keras" \
  --vectorizer-path "outputs/text_vectorizer.pkl" \
  --nb-model-path "outputs/naive_bayes.pkl" \
  --tfidf-path "outputs/tfidf_vectorizer.pkl"
```

## Prediction

```bash
python predict.py \
  --text "The movie was excellent and beautifully acted." \
  --model-path "outputs/hybrid_model.keras" \
  --vectorizer-path "outputs/text_vectorizer.pkl" \
  --nb-model-path "outputs/naive_bayes.pkl" \
  --tfidf-path "outputs/tfidf_vectorizer.pkl"
```

## Published Result

The publication reports a best accuracy of:

```text
96.25%
```

for batch size `128` after 5 epochs.

Results may vary depending on preprocessing, random initialization, environment, and hardware.

## Citation

```bibtex
@inproceedings{papadimitriou2024imdbhybrid,
  title={Advancing Sentiment Analysis of IMDB Movie Reviews with a Hybrid Multinomial Naive Bayes and LSTM Approach},
  author={Papadimitriou, Orestis and Kanavos, Athanasios and Vonitsanos, Gerasimos and Maragoudakis, Manolis and Mylonas, Phivos},
  year={2024}
}
```

## License

This project is released under the MIT License.
