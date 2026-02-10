import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure NLTK data is available
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

def train_and_save():
    print("Loading data...")
    try:
        df = pd.read_csv('spam.csv')
    except FileNotFoundError:
        print("Error: 'spam.csv' not found. Please ensure the dataset is downloaded.")
        return

    print("Preprocessing text...")
    df['clean_message'] = df['message'].apply(preprocess_text)
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    print("Vectorizing...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['clean_message']).toarray()
    y = df['label_num'].values

    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Model trained with accuracy: {accuracy:.4f}")

    print("Saving model and vectorizer...")
    joblib.dump(model, 'spam_model.pkl')
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
    print("Done! Files saved: 'spam_model.pkl', 'tfidf_vectorizer.pkl'")

if __name__ == "__main__":
    train_and_save()
