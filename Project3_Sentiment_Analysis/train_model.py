# Project 3: Movie Review Sentiment Analysis
# File: train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Download NLTK data
print("📥 Downloading NLTK data...")
nltk.download('stopwords', quiet=True)

# Step 1: Create Sample Dataset (In real project, use IMDB dataset from Kaggle)
print("\n📊 Creating Sample Dataset...")
reviews = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film, waste of time and money. Very disappointed.",
    "Amazing acting and great storyline. Highly recommend!",
    "Boring and predictable. Would not watch again.",
    "One of the best movies I've ever seen. Masterpiece!",
    "Awful movie, poor script and bad acting.",
    "Incredible cinematography and touching story.",
    "Not worth watching. Very disappointing experience.",
    "Excellent film with great performances from the cast.",
    "Horrible movie, completely unwatchable.",
    "Loved the plot twists and character development!",
    "Waste of time, very poorly made film.",
    "Brilliant direction and outstanding performances.",
    "Terrible waste of money, avoid this movie.",
    "Heart-warming story with excellent execution.",
    "Disappointing and boring, couldn't finish it.",
    "Spectacular visual effects and engaging plot!",
    "Poor quality, terrible storyline and acting.",
    "Must watch! Amazing movie from start to finish.",
    "Avoid this disaster of a film at all costs."
] * 50  # Multiply to get more samples

sentiments = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 50

df = pd.DataFrame({
    'review': reviews,
    'sentiment': sentiments  # 1 = Positive, 0 = Negative
})

print(f"Dataset Shape: {df.shape}")
print("\nSample Reviews:")
print(df.head())
print(f"\nPositive Reviews: {df['sentiment'].sum()}")
print(f"Negative Reviews: {len(df) - df['sentiment'].sum()}")

# Step 2: Text Preprocessing Function
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

print("\n🔄 Preprocessing text data...")
df['cleaned_review'] = df['review'].apply(preprocess_text)

# Step 3: Split Data
X = df['cleaned_review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Vectorize Text using TF-IDF
print("\n🔄 Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 5: Train Logistic Regression Model
print("\n🔄 Training Logistic Regression Model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Step 6: Make Predictions
y_pred = model.predict(X_test_vec)

# Step 7: Evaluate Model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Training Complete!")
print(f"📊 Accuracy: {accuracy*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# Step 8: Test with Sample Reviews
print("\n🎯 Testing with Sample Reviews:")
test_samples = [
    "This movie is absolutely wonderful!",
    "Terrible film, very bad experience.",
    "Great acting and storyline!"
]

for sample in test_samples:
    cleaned = preprocess_text(sample)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    
    sentiment = "POSITIVE 😊" if prediction == 1 else "NEGATIVE 😞"
    confidence = max(probability) * 100
    
    print(f"\nReview: {sample}")
    print(f"Prediction: {sentiment} (Confidence: {confidence:.2f}%)")

# Step 9: Save Model and Vectorizer
with open('sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("\n💾 Model saved as 'sentiment_model.pkl'")
print("💾 Vectorizer saved as 'tfidf_vectorizer.pkl'")
print("\n✅ Project 3 Complete! Now run the Streamlit app.")