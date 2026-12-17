
import streamlit as st
import joblib
import re

# Load trained ML model
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Custom styling

st.markdown("""
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #172033;
    }

    h1 {
        color: #123B75 !important;
        text-align: center;
        font-weight: 800;
    }

    h2, h3, p, label, .stMarkdown {
        color: #172033 !important;
    }

    .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #172033 !important;
        border: 2px solid #B8C7DA !important;
        border-radius: 10px;
        font-size: 16px;
    }

    .stTextArea textarea::placeholder {
        color: #667085 !important;
    }

    .stButton button {
        background-color: #155EEF !important;
        color: #FFFFFF !important;
        border-radius: 10px;
        border: none;
        font-weight: bold;
        padding: 10px;
    }

    .stButton button:hover {
        background-color: #1047B5 !important;
        color: #FFFFFF !important;
    }

    [data-testid="stMetricValue"] {
        color: #123B75 !important;
    }

    [data-testid="stMetricLabel"] {
        color: #344054 !important;
    }

    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# Website heading
st.title("📩 SMS Spam Detector")

st.write(
    "Detect unwanted SMS messages using "
    "Machine Learning and Natural Language Processing."
)

st.divider()

# Input message
message = st.text_area(
    "Enter your SMS message",
    placeholder="Type or paste your message here...",
    height=150
)

# Analyze button
if st.button("🔍 Analyze Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        cleaned = clean_text(message)

        # Convert text into TF-IDF features
        features = tfidf.transform([cleaned])

        # Predict message category
        prediction = model.predict(features)[0]

        # Calculate model probability estimate
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        st.divider()

       
    if prediction == 1:
        st.markdown("""
            <div style="
                background-color: #B42318;
                color: #FFFFFF;
                padding: 20px;
                border-radius: 12px;
                text-align: center;
                font-size: 24px;
                font-weight: bold;
                border: 2px solid #7A271A;
            ">
                🚨 SPAM MESSAGE DETECTED!
                <div style="font-size: 15px; margin-top: 8px;">
                    Warning: This message may be unwanted or fraudulent.
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
            <div style="
                background-color: #067647;
                color: #FFFFFF;
                padding: 20px;
                border-radius: 12px;
                text-align: center;
                font-size: 24px;
                font-weight: bold;
                border: 2px solid #05603A;
            ">
                ✅ NOT SPAM - LEGITIMATE MESSAGE
                <div style="font-size: 15px; margin-top: 8px;">
                    This message is classified as legitimate by the model.
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)


    st.metric(
            "Model confidence estimate",
            f"{confidence:.2f}%"
        )

    st.caption(
            "Predictions are estimates and do not guarantee "
            "that a message is safe."
        )

st.divider()

st.caption(
    "Powered by Python | TF-IDF | Complement Naive Bayes"
)
