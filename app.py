import joblib
import pandas as pd
import streamlit as st

THRESHOLD = 0.40  # below this the app says "unsure"

st.set_page_config(page_title="BBC News Classifier", layout="wide")
st.title("📰 BBC News Classifier")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def predict(texts):
    model = load_model()
    proba = model.predict_proba(texts)
    known = model[0].transform(texts).getnnz(axis=1)  # words the model knows
    conf = proba.max(axis=1)
    labels = [
        model.classes_[p.argmax()] if c >= THRESHOLD and k else "unsure"
        for p, c, k in zip(proba, conf, known)
    ]
    return labels, conf.round(2)


single, batch = st.tabs(["Single article", "Batch CSV"])

with single:
    text = st.text_area("News text", height=200)
    if st.button("Predict"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            labels, conf = predict([text])
            st.success(f"Category: **{labels[0]}** (top probability {conf[0]:.0%})")

with batch:
    file = st.file_uploader("CSV with a 'text' column", type="csv")
    if file:
        data = pd.read_csv(file)
        if "text" not in data.columns:
            st.error("CSV must have a column named 'text'.")
        else:
            data = data.dropna(subset=["text"])
            if data.empty:
                st.warning("No text rows found.")
            else:
                data["category"], data["probability"] = predict(data["text"].astype(str))
                st.dataframe(data)
                st.download_button("Download predictions", data.to_csv(index=False),
                                   "predictions.csv", "text/csv")

