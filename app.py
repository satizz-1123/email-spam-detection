import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📧 Email Spam Detection")

email = st.text_area("Enter Email Content")

if st.button("Predict"):

    vector = vectorizer.transform([email])

    prediction = model.predict(vector)

    if prediction[0] == 1:
        st.error("🚨 Spam Email")
    else:
        st.success("✅ Not Spam Email")