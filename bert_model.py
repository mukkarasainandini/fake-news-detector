"""
BERT Fake News Detector
-----------------------
Advanced NLP model using HuggingFace Transformers.
"""

from transformers import pipeline


print("Loading BERT Model...")

classifier = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)

print("BERT Model Loaded Successfully!\n")


# -------------------------------
# USER INPUT
# -------------------------------
news = input("Enter News Article:\n\n")


# -------------------------------
# PREDICTION
# -------------------------------
result = classifier(news)

print("\nPrediction Result:\n")
print(result)