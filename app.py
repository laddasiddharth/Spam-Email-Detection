from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

app = Flask(__name__)

# Ensure NLTK data is available
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Load model and vectorizer
try:
    model = joblib.load('spam_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    print("Error: Model files not found. Please run 'train_model.py' first.")
    exit(1)

def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    message = ""
    if request.method == 'POST':
        message = request.form['message']
        if message:
            # Transform and predict
            vect = tfidf.transform([preprocess_text(message)]).toarray()
            pred = model.predict(vect)[0]
            prediction = "Spam" if pred == 1 else "Ham"
            
    return render_template('index.html', prediction=prediction, message=message)

if __name__ == '__main__':
    app.run(debug=True)
