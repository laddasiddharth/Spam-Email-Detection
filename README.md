# 📧 Spam Email Detection System

A complete **End-to-End Machine Learning Project** that detects spam emails using Natural Language Processing (NLP) and Naive Bayes. This project includes a **Jupyter Notebook** for analysis, a **Flask Web App** for real-time testing, and an **Email Monitor Script** to filter your actual inbox.

![Confusion Matrix](confusion_matrix.png)

---

## 🚀 Key Features

- **Machine Learning Engine**: Trained on the SMS Spam Collection dataset (5,574 messages) with **98% Accuracy**.
- **Web Interface**: A clean, responsive web app built with **Flask** & **Bootstrap** to test messages in real-time.
- **Real-Time Email Monitor**: An automated script (`email_monitor.py`) that connects to your email (Gmail/Outlook) via IMAP and flags spam.
- **Robust Preprocessing**: Full NLP pipeline including tokenization, stop-word removal, and TF-IDF vectorization.
- **False Positive Protection**: Optimized for **100% Precision** (Zero non-spam emails strictly classified as spam).

---

## 🛠️ Tech Stack

- **Language**: Python 3.x
- **Machine Learning**: Scikit-Learn, Naive Bayes (MultinomialNB)
- **NLP**: NLTK (Natural Language Toolkit)
- **Web Framework**: Flask
- **Data Handling**: Pandas, NumPy, Joblib
- **Frontend**: HTML5, CSS3, Bootstrap 5

---

## 📂 Project Structure

| File                   | Description                                                                               |
| :--------------------- | :---------------------------------------------------------------------------------------- |
| `SpamDetection.ipynb`  | **Jupyter Notebook** for data exploration, visualization, and model building.             |
| `app.py`               | **Flask Web Application** to interact with the model via a browser.                       |
| `email_monitor.py`     | **Integration Script** to connect to real email accounts (Gmail/Outlook) and filter spam. |
| `train_model.py`       | Script to **retrain and save** the model artifacts (`.pkl` files).                        |
| `spam.csv`             | The raw dataset used for training (SMS Spam Collection).                                  |
| `spam_model.pkl`       | The saved Machine Learning model.                                                         |
| `tfidf_vectorizer.pkl` | The saved TF-IDF vectorizer (needed for text processing).                                 |
| `requirements.txt`     | List of Python dependencies.                                                              |

---

## 🏃‍♂️ Getting Started

### 1. Install Dependencies

Make sure you have Python installed, then run:

```bash
pip install -r requirements.txt
```

### 2. Train the Model

Before running the app, you need to generate the "brain" (model files). Run:

```bash
python train_model.py
```

_This will create `spam_model.pkl` and `tfidf_vectorizer.pkl`._

### 3. Run the Web Application

To test the model in your browser:

```bash
python app.py
```

👉 Open **http://127.0.0.1:5000/** in your browser.

### 4. Integrate with your Real Email (Optional)

To use this script to filter your actual inbox, follow these steps:

#### Step 1: Enable IMAP access

Most providers (Gmail, Outlook) have this enabled by default, but check your settings to be sure.

#### Step 2: Generate an App Password (Crucial!)

For security reasons, you cannot use your regular email password. You must generate a unique "App Password".

- **Gmail**: Go to [Google Account](https://myaccount.google.com/) -> Security -> 2-Step Verification -> App Passwords. Create one named "SpamScript".
- **Outlook**: Go to Account Security -> Advanced Security Options -> Create a new App Password.

#### Step 3: Configure the Script

Open `email_monitor.py` and update the configuration section:

```python
EMAIL_USER = "your_email@gmail.com"
EMAIL_PASS = "your_16_char_app_password"  # Paste the App Password here
IMAP_SERVER = "imap.gmail.com"            # Use "outlook.office365.com" for Outlook
```

#### Step 4: Run the Monitor

```bash
python email_monitor.py
```

_The script will now run in the background, checking your inbox every 60 seconds. It will print an alert whenever a Spam email is detected._

---

## 📊 Model Performance

| Metric        | Score       | Note                                                    |
| :------------ | :---------- | :------------------------------------------------------ |
| **Accuracy**  | **98.03%**  | Overall correctness                                     |
| **Precision** | **100.00%** | **CRITICAL**: No legitimate emails were marked as spam. |
| **Recall**    | **85.23%**  | Percentage of total spam caught.                        |
| **F1-Score**  | **92.03%**  | Balanced score.                                         |

---

## 🧠 How It Works

1.  **Text Preprocessing**: The system uses `NLTK` to clean text:
    - Converts to lowercase.
    - Removes punctuation (`!`, `?`, `.`).
    - Removes "stop words" (common words like _the, is, and_).
2.  **Vectorization**: Uses **TF-IDF** to convert text into numbers based on word importance.
3.  **Prediction**: The **Multinomial Naive Bayes** classifier calculates the probability of a message being Spam vs. Ham.

---

## 📜 Author

Developed as a Machine Learning Portfolio Project.
