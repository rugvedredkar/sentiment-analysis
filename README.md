# 🎯 Sentiment Analysis and Social Media Analytics in Brand Management

---

## 📌 Project Overview

This project implements a complete **Sentiment Analysis pipeline** for brand-related social media content using Natural Language Processing (NLP) and traditional Machine Learning algorithms. The system automatically classifies tweets and reviews as **Positive**, **Negative**, or **Neutral** and generates visual analytics to support brand management decision-making.

---

## 🚀 Features

- ✅ Loads and processes CSV files containing tweets or reviews
- ✅ Full NLP preprocessing pipeline (tokenization, lemmatization, negation handling)
- ✅ Auto-labels data using VADER sentiment analysis
- ✅ Trains and compares two ML models — **Naive Bayes** and **SVM**
- ✅ Automatically selects the best performing model
- ✅ Generates 4 visual charts saved as PNG
- ✅ Exports predictions to a CSV file

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine Learning (SVM, Naive Bayes) |
| Pandas | Data manipulation |
| Matplotlib & Seaborn | Data visualization |
| VADER | Sentiment auto-labeling |
| TF-IDF | Feature extraction |

---

## 📁 Project Structure

```
sentiment_project/
│
├── sentiment_analysis.py    ← Main script (run this)
├── .gitignore               ← Git ignore rules
├── README.md                ← You are here
│
├── data/
│   └── tweets.csv           ← Your input CSV file (not included)
│
└── outputs/
    ├── sentiment_results.csv  ← Predictions output
    └── sentiment_charts.png   ← Generated charts
```

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/rugvedredkar/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Install required packages
```bash
pip3 install pandas scikit-learn nltk matplotlib seaborn
```

### 3. Add your data
- Create a `data/` folder in the project directory
- Place your CSV file inside it named `tweets.csv`
- Make sure your CSV has a column called `SentimentText`

### 4. Run the script
```bash
python3 sentiment_analysis.py
```

---

## 📊 NLP Preprocessing Pipeline

The text preprocessing pipeline applies the following steps to every tweet:

```
Raw Tweet
    │
    ▼
1. Emoticon Conversion     :) → happy
    │
    ▼
2. URL Removal             Remove http:// links
    │
    ▼
3. Mention & Hashtag       Remove @user, keep #text
    │
    ▼
4. Special Character       Remove punctuation & numbers
    │
    ▼
5. Lowercasing             ALL TEXT → all text
    │
    ▼
6. Tokenization            "not good" → ["not", "good"]
    │
    ▼
7. Stop Word Removal       Remove "the", "is", "and" etc.
    │
    ▼
8. Lemmatization           "running" → "run"
    │
    ▼
9. Negation Handling       "not good" → "NOT_good"
    │
    ▼
Clean Text ✓
```

---

## 🤖 Models Used

### Naive Bayes
- Probabilistic classifier based on Bayes' theorem
- Fast and efficient for text classification
- Works well as a strong baseline model

### Support Vector Machine (SVM)
- Finds optimal hyperplane to separate sentiment classes
- Uses TF-IDF weighted features with unigrams and bigrams
- Generally achieves higher accuracy than Naive Bayes on text data

The system automatically compares both models and selects the best one based on accuracy.

---

## 📈 Output Charts

The script generates a PNG file containing 4 charts:

| Chart | Description |
|---|---|
| Donut Chart | Overall sentiment distribution (%) |
| Bar Chart | Tweet count per sentiment category |
| Accuracy Comparison | Naive Bayes vs SVM accuracy |
| Confusion Matrix | Detailed classification breakdown |

---

## 📂 Output CSV Format

The `sentiment_results.csv` file contains:

| Column | Description |
|---|---|
| SentimentText | Original tweet text |
| cleaned_text | Preprocessed text |
| sentiment | Predicted label (positive/negative/neutral) |
| model_used | Which model made the prediction |

---

## 🔬 Methodology

1. **Data Collection** — CSV file of tweets loaded via Pandas
2. **Preprocessing** — 8-step NLP pipeline using NLTK
3. **Feature Extraction** — TF-IDF vectorization (unigrams + bigrams)
4. **Auto Labeling** — VADER used for distant supervision labeling
5. **Model Training** — Naive Bayes and SVM trained on 80% of data
6. **Evaluation** — Tested on 20% held-out test set
7. **Prediction** — Best model applied to all rows
8. **Visualization** — Results saved as charts and CSV

---

## 📋 Requirements

```
pandas
scikit-learn
nltk
matplotlib
seaborn
```

Install all at once:
```bash
pip3 install pandas scikit-learn nltk matplotlib seaborn
```

---

## ⚠️ Note on Data

The dataset (`tweets.csv`) is not included in this repository due to its large size. The system works with any CSV file containing a text column. Simply rename your column to `SentimentText` or update the `TEXT_COLUMN` variable in the script.

---

<p align="center">
  Made with ❤️ by rugvedredkar
</p>
