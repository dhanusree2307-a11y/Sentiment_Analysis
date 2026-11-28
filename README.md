# Movie Review Sentiment Analyzer 🎭

A Streamlit web application that predicts whether a movie review has a **Positive** or **Negative** sentiment using Natural Language Processing (NLP). This project is part of the PEP DSA Program.

## 🚀 Features
- **Real-time Sentiment Analysis:** Enter any movie review and get instant feedback.
- **Confidence Metrics:** Displays the model's confidence level and probability breakdown for both classes.
- **Text Preprocessing:** Automatically handles text cleaning, including lowercasing, punctuation removal, and stopword filtering.
- **Interactive UI:** Includes sample reviews for quick testing and expandable sections for detailed insights (processed text).

## 🛠️ Technology Stack
- **Python** (Core logic)
- **Streamlit** (Web framework)
- **Scikit-learn** (Machine Learning / TF-IDF Vectorization)
- **NLTK** (Natural Language Toolkit for text processing)
- **Pickle** (Model serialization)

## 📁 Project Structure
- `app.py`: The main Streamlit application script.
- `train_model.py`: Script to train the sentiment model and generate the `.pkl` files.
- `sentiment_model.pkl`: The trained machine learning model (generated after training).
- `tfidf_vectorizer.pkl`: The fitted TF-IDF vectorizer (generated after training).

## ⚙️ Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/movie-sentiment-analyzer.git
   cd movie-sentiment-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit nltk scikit-learn
   ```

3. **Train the Model**
   Before running the app, you must generate the model and vectorizer files:
   ```bash
   python train_model.py
   ```

4. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## 📖 How It Works
1. **Input:** The user provides a movie review via a text area.
2. **Preprocessing:** The text is cleaned (lowercase, no special characters) and stopwords (e.g., "the", "is", "at") are removed.
3. **Vectorization:** The cleaned text is converted into numerical data using a pre-trained **TF-IDF Vectorizer**.
4. **Prediction:** A **Machine Learning model** (e.g., Logistic Regression or Naive Bayes) predicts the sentiment.
5. **Output:** The result is displayed as "Positive" or "Negative" with a confidence percentage.

---
