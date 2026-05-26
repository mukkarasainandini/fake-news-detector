import pandas as pd
import re
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.linear_model import PassiveAggressiveClassifier

# =========================
# LOAD DATASETS
# =========================

fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# =========================
# ADD LABELS
# =========================

fake["label"] = "FAKE"
true["label"] = "REAL"

# =========================
# COMBINE DATA
# =========================

df = pd.concat([fake, true])

# =========================
# KEEP REQUIRED COLUMNS
# =========================

df = df[["text", "label"]]

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df["cleaned"] = df["text"].apply(clean_text)

# =========================
# INPUT AND OUTPUT
# =========================

X = df["cleaned"]
y = df["label"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# TF-IDF
# =========================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =========================
# MODEL
# =========================

model = PassiveAggressiveClassifier(max_iter=1000)

# =========================
# TRAIN MODEL
# =========================

model.fit(X_train_tfidf, y_train)

# =========================
# PREDICT
# =========================

y_pred = model.predict(X_test_tfidf)

# =========================
# ACCURACY
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# =========================
# SAVE MODEL
# =========================

os.makedirs("models", exist_ok=True)

with open("models/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model Saved Successfully")
print("accuracy:", accuracy*100)
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')

plt.savefig("confusion_matrix.png")