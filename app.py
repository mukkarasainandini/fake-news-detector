import streamlit as st
import pickle
import re

# =========================
# LOAD MODEL
# =========================

with open("models/fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# =========================
# TEXT CLEANING
# =========================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text

# =========================
# PAGE TITLE
# =========================

st.title("📰 AI Fake News Detector")

st.write(
    "Enter news article or upload txt file"
)

# =========================
# TEXT INPUT
# =========================

news_text = st.text_area(
    "Enter News Article",
    height=200
)

# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload News File",
    type=["txt"]
)

# =========================
# BUTTON
# =========================

if st.button("Detect News"):

    # Read uploaded file
    if uploaded_file is not None:
        news_text = uploaded_file.read().decode("utf-8")

    # Check empty input
    if news_text.strip() == "":
        st.warning("Please enter news text.")

    else:

        # Clean text
        cleaned_text = clean_text(news_text)

        # Convert to TF-IDF
        vectorized_text = vectorizer.transform([cleaned_text])

        # Prediction
        prediction = model.predict(vectorized_text)

        # Result
        st.subheader("Prediction Result")

        if prediction[0] == "FAKE":
            st.error("Prediction: FAKE")

        else:
            st.success("Prediction: REAL")