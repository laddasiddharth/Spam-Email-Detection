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

| File                  | Description                                                                   |
| :-------------------- | :---------------------------------------------------------------------------- |
| `SpamDetection.ipynb` | **Jupyter Notebook** for data exploration, visualization, and model building. |
| `app.py`              | **Flask Web Application** to interact with the model via a browser.           |
| `email_monitor.py`    | **Automation Script** to connect to your email inbox and detect spam live.    |
| `train_model.py`      | script to **retrain and save** the model (`.pkl` files) if data changes.      |
| `spam.csv`            | The raw dataset used for training (SMS Spam Collection).                      |
| `spam_model.pkl`      | The saved Machine Learning model (generated after training).                  |
| `requirements.txt`    | List of Python dependencies.                                                  |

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

### 4. Run the Email Monitor (Optional)

To use this on your real email account:

1.  Open `email_monitor.py`.
2.  Edit the `EMAIL_USER` and `EMAIL_PASS` variables with your credentials (use an **App Password** for Gmail).
3.  Run the script:

```bash
python email_monitor.py
```

_The script will check your inbox every 60 seconds and alert you if Spam is detected._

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
