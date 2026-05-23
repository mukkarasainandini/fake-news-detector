"""
Fake News Detector - Training Script
------------------------------------
Professional NLP pipeline using:
- TF-IDF Vectorizer
- Logistic Regression
- Evaluation Metrics
- Model Saving
"""

import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# -------------------------------
# TEXT CLEANING
# -------------------------------
def clean_text(text: str) -> str:
    """Clean and normalize text."""

    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# -------------------------------
# LOAD DATASET
# -------------------------------
print("=" * 60)
print("FAKE NEWS DETECTOR - TRAINING")
print("=" * 60)


df = pd.read_csv("dataset/news.csv")

print(f"\nDataset Loaded Successfully: {len(df)} rows")
print("\nClass Distribution:")
print(df["label"].value_counts())


# -------------------------------
# PREPROCESSING
# -------------------------------
df["cleaned"] = df["text"].apply(clean_text)

X = df["cleaned"]
y = df["label"]


# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")


# -------------------------------
# MACHINE LEARNING PIPELINE
# -------------------------------
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),
    ),
])


# -------------------------------
# TRAIN MODEL
# -------------------------------
print("\nTraining Model...")

pipeline.fit(X_train, y_train)

print("Model Trained Successfully!")


# -------------------------------
# EVALUATION
# -------------------------------
y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------------
# CONFUSION MATRIX
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["FAKE", "REAL"],
    yticklabels=["FAKE", "REAL"],
)

plt.title("Fake News Detector - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)

print("\nConfusion Matrix Saved -> confusion_matrix.png")


# -------------------------------
# SAVE MODEL
# -------------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(pipeline, "models/fake_news_model.pkl")

print("Model Saved -> models/fake_news_model.pkl")

print("\nTraining Complete!")