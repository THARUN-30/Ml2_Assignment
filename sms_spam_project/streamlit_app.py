import joblib
import streamlit as st

st.set_page_config(page_title="SMS Spam Detector", page_icon="📱", layout="centered")
st.title("📱 SMS Spam Detector")
st.write("Paste an SMS message and I'll predict whether it's **Spam** or **Ham**.")

@st.cache_resource
def load_artifacts():
    return joblib.load("artifacts/spam_model.joblib")

try:
    artifacts = load_artifacts()
    model = artifacts["model"]
    vectorizer = artifacts["vectorizer"]
    st.success("Model loaded.")
except Exception as e:
    st.error("Model not found. Train it first by running `python sms_spam_rf.py` to create artifacts/spam_model.joblib.")
    st.stop()

text = st.text_area("Your SMS message:", height=150, placeholder="Congratulations! You have won a prize...")

threshold = st.slider("Decision threshold (spam if probability ≥ threshold)", 0.05, 0.95, 0.50, 0.01)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter a message.")
    else:
        X = vectorizer.transform([text])
        proba = float(model.predict_proba(X)[0, 1])
        pred = "Spam" if proba >= threshold else "Ham"
        st.subheader(f"Prediction: {pred}")
        st.write(f"Spam probability: {proba:.3f}")
        st.caption("Adjust the threshold to trade-off precision and recall.")
