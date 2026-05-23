"""
Fake News Detector - Streamlit Web App
--------------------------------------
Features:
- News prediction
- Confidence scores
- File upload support
- Clean UI
"""

import re
import joblib
import streamlit as st
from PyPDF2 import PdfReader


# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
)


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


# -------------------------------
# TITLE
# -------------------------------
st.title("📰 AI Fake News Detector")

st.write(
    "Paste a news article or upload a text/PDF file to detect whether it is REAL or FAKE."
)


# -------------------------------
# TEXT INPUT
# -------------------------------
news_input = st.text_area(
    "Enter News Article",
    height=250,
)


# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload News File",
    type=["txt", "pdf"],
)


# -------------------------------
# READ FILE
# -------------------------------
if uploaded_file is not None:

    if uploaded_file.type == "text/plain":
        news_input = uploaded_file.read().decode("utf-8")

    elif uploaded_file.type == "application/pdf":

        pdf_reader = PdfReader(uploaded_file)

        extracted_text = ""

        for page in pdf_reader.pages:
            extracted_text += page.extract_text()

        news_input = extracted_text

    st.success("File uploaded successfully!")


# -------------------------------
# PREDICTION BUTTON
# -------------------------------
if st.button("Detect News"):

    if not news_input.strip():
        st.warning("Please enter or upload a news article.")

    else:

        cleaned = clean_text(news_input)

        prediction = model.predict([cleaned])[0]

        probabilities = model.predict_proba([cleaned])[0]

        classes = model.classes_

        st.subheader("Prediction Result")

        if prediction == "REAL":
            st.success(f"Prediction: {prediction}")
        else:
            st.error(f"Prediction: {prediction}")

        st.subheader("Confidence Scores")

        for label, score in zip(classes, probabilities):
            st.write(f"{label}: {score * 100:.2f}%")