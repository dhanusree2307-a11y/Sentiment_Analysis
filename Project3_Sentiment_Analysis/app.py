# Project 3: Movie Review Sentiment Analysis - Web App
# File: app.py

import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords
try:
    stopwords.words('english')
except:
    nltk.download('stopwords', quiet=True)

# Page Configuration
st.set_page_config(
    page_title="Sentiment Analyzer", 
    page_icon="🎭", 
    layout="centered"
)

# Title
st.title("🎭 Movie Review Sentiment Analyzer")
st.markdown("### Analyze the sentiment of movie reviews")
st.markdown("---")

# Text preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Load model and vectorizer
@st.cache_resource
def load_models():
    try:
        with open('sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None

model, vectorizer = load_models()

if model is None or vectorizer is None:
    st.error("⚠️ Model files not found! Please run 'train_model.py' first.")
    st.info("Run this command in terminal: `python train_model.py`")
else:
    # Text input
    review_text = st.text_area(
        "📝 Enter a movie review:",
        height=150,
        placeholder="Type your movie review here... (e.g., 'This movie was amazing! Great acting and storyline.')"
    )
    
    # Sample reviews for testing
    with st.expander("💡 Try sample reviews"):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("😊 Positive Sample"):
                review_text = "This movie is absolutely fantastic! The acting is superb and the story is engaging from start to finish."
                st.rerun()
        with col2:
            if st.button("😞 Negative Sample"):
                review_text = "Terrible movie, complete waste of time. Poor acting and boring storyline."
                st.rerun()
    
    st.markdown("---")
    
    # Analyze button
    if st.button("🔍 Analyze Sentiment", type="primary"):
        if review_text.strip():
            with st.spinner("Analyzing..."):
                # Preprocess and predict
                cleaned_text = preprocess_text(review_text)
                vectorized = vectorizer.transform([cleaned_text])
                prediction = model.predict(vectorized)[0]
                probability = model.predict_proba(vectorized)[0]
                
                confidence = max(probability) * 100
                
                # Display result
                if prediction == 1:
                    st.success("### 😊 POSITIVE Sentiment")
                    st.balloons()
                else:
                    st.error("### 😞 NEGATIVE Sentiment")
                
                # Show confidence
                st.metric("Confidence Level", f"{confidence:.2f}%")
                
                # Show probability breakdown
                col1, col2 = st.columns(2)
                with col1:
                    st.info(f"**Positive:** {probability[1]*100:.2f}%")
                with col2:
                    st.warning(f"**Negative:** {probability[0]*100:.2f}%")
                
                # Show processed text
                with st.expander("🔧 View Processed Text"):
                    st.code(cleaned_text)
        else:
            st.warning("⚠️ Please enter a review to analyze!")

# Instructions
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. Type or paste a movie review in the text box
    2. Click 'Analyze Sentiment' to get the prediction
    3. The model will classify it as Positive or Negative
    4. Check the confidence score to see how certain the model is
    
    **Tips:**
    - Longer reviews generally give more accurate results
    - Try the sample reviews to see how it works
    - The model analyzes the overall tone and emotion of the text
    """)

# Footer
st.markdown("---")
st.markdown("**Project 3: NLP - Sentiment Analysis** | PEP DSA Program")