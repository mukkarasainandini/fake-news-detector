"""
Fake News Detector - Prediction Script
--------------------------------------
Predict whether a news article is:
- REAL
- FAKE
"""

import re
import joblib


# -------------------------------
# TEXT CLEANING
# -------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("models/fake_news_model.pkl")

print("Model Loaded Successfully!")


# -------------------------------
# USER INPUT
# -------------------------------
news = input("\nEnter News Article:\n\n")

cleaned = clean_text(news)


# -------------------------------
# PREDICTION
# -------------------------------
prediction = model.predict([cleaned])[0]

probabilities = model.predict_proba([cleaned])[0]
classes = model.classes_


# -------------------------------
# DISPLAY RESULTS
# -------------------------------
print("\n" + "=" * 50)
print("FAKE NEWS DETECTOR RESULT")
print("=" * 50)

print(f"\nPrediction: {prediction}")

print("\nConfidence Scores:")

for label, score in zip(classes, probabilities):
    print(f"{label:<10}: {score * 100:.2f}%")

print("=" * 50)