# ============================================================
#   SENTIMENT ANALYSIS SYSTEM
#   For: tweets.csv | Text Column: SentimentText
#   Models: Naive Bayes + Support Vector Machine (SVM)
#   Rows: First 10,000 only
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import ssl
import warnings
warnings.filterwarnings('ignore')

# ── Fix SSL on Mac before NLTK downloads ─────────────────────
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# ── NLTK setup ───────────────────────────────────────────────
import nltk

resources = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'wordnet',
    'averaged_perceptron_tagger',
    'averaged_perceptron_tagger_eng',
    'vader_lexicon',
    'omw-1.4'
]

print("\n" + "="*60)
print("  SENTIMENT ANALYSIS SYSTEM — STARTING")
print("="*60)
print("\n[0/6] Downloading NLTK resources ...")
for r in resources:
    try:
        nltk.download(r, quiet=True)
        print(f"  ✓ {r}")
    except Exception as e:
        print(f"  ⚠ Could not download {r}: {e}")

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ── Scikit-learn ─────────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report,
                             confusion_matrix,
                             accuracy_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

# ============================================================
#  CONFIGURATION
# ============================================================
CSV_FILE     = 'data/tweets.csv'
TEXT_COLUMN  = 'SentimentText'
OUTPUT_DIR   = 'outputs'
RESULTS_CSV  = os.path.join(OUTPUT_DIR, 'sentiment_results.csv')
CHART_FILE   = os.path.join(OUTPUT_DIR, 'sentiment_charts.png')
MAX_ROWS     = 10000   # ← only first 10,000 rows
TEST_SIZE    = 0.20
RANDOM_STATE = 42

COLORS = {
    'positive' : '#2ECC71',
    'neutral'  : '#95A5A6',
    'negative' : '#E74C3C'
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
#  STEP 1 — LOAD DATA
# ============================================================
print(f"\n[1/6] Loading first {MAX_ROWS:,} rows "
      f"from '{CSV_FILE}' ...")

try:
    df = pd.read_csv(CSV_FILE, encoding='utf-8',
                     nrows=MAX_ROWS)
except UnicodeDecodeError:
    df = pd.read_csv(CSV_FILE, encoding='latin-1',
                     nrows=MAX_ROWS)

if TEXT_COLUMN not in df.columns:
    print(f"\n  ERROR: Column '{TEXT_COLUMN}' not found.")
    print(f"  Columns available: {list(df.columns)}")
    exit()

print(f"  ✓ Loaded {len(df):,} rows successfully.")
print(f"  ✓ Columns found: {list(df.columns)}")

df = df[df[TEXT_COLUMN].notna()].copy()
df = df[df[TEXT_COLUMN].str.strip() != ''].copy()
df.reset_index(drop=True, inplace=True)
print(f"  ✓ {len(df):,} rows after removing empty text.")

# ============================================================
#  STEP 2 — PREPROCESS TEXT
# ============================================================
print("\n[2/6] Preprocessing text ...")
print("      (This may take a minute — please wait)")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

EMOTICON_MAP = {
    ':)'  : 'happy',   ':-)'  : 'happy',
    ':D'  : 'happy',   ':-D'  : 'happy',
    ':('  : 'sad',     ':-('  : 'sad',
    ':/'  : 'unsure',  ':-/'  : 'unsure',
    '<3'  : 'love',    ':@'   : 'angry',
    ':o'  : 'surprised'
}

NEGATION_WORDS = {
    'not', 'no', 'never', 'neither', 'nor',
    'nobody', 'nothing', 'nowhere', 'without',
    "n't", 'cannot', "can't", "won't", "don't",
    "doesn't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "wouldn't", "couldn't", "shouldn't"
}

def get_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    if tag.startswith('V'): return wordnet.VERB
    if tag.startswith('R'): return wordnet.ADV
    return wordnet.NOUN

def preprocess(text):
    if not isinstance(text, str):
        return ''
    for emo, word in EMOTICON_MAP.items():
        text = text.replace(emo, f' {word} ')
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    tokens = word_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)
    tokens = [
        lemmatizer.lemmatize(tok, get_wordnet_pos(pos))
        for tok, pos in pos_tags
        if tok not in stop_words and len(tok) > 2
    ]
    result, negate, count = [], False, 0
    for tok in tokens:
        if tok in NEGATION_WORDS:
            negate, count = True, 0
            result.append(tok)
        elif negate and count < 3:
            result.append(f'NOT_{tok}')
            count += 1
        else:
            negate = False
            result.append(tok)
    return ' '.join(result)

# Progress counter so you know it is running
total   = len(df)
cleaned = []
for i, text in enumerate(df[TEXT_COLUMN], 1):
    cleaned.append(preprocess(text))
    if i % 1000 == 0:
        print(f"      Processed {i:,} / {total:,} rows ...")

df['cleaned_text'] = cleaned

before = len(df)
df = df[df['cleaned_text'].str.strip() != ''].copy()
df.reset_index(drop=True, inplace=True)
print(f"  ✓ Preprocessing done.")
print(f"  ✓ {before - len(df)} rows removed "
      f"(empty after cleaning).")
print(f"  ✓ {len(df):,} rows ready for analysis.")

# ============================================================
#  STEP 3 — AUTO-LABEL WITH VADER
# ============================================================
print("\n[3/6] Auto-labeling sentiment with VADER ...")

sia = SentimentIntensityAnalyzer()

def vader_label(text):
    score = sia.polarity_scores(str(text))['compound']
    if score >= 0.05:
        return 'positive'
    elif score <= -0.05:
        return 'negative'
    else:
        return 'neutral'

df['sentiment_label'] = df[TEXT_COLUMN].apply(vader_label)

dist  = df['sentiment_label'].value_counts()
total = len(df)
print("  ✓ Label distribution:")
for label, count in dist.items():
    bar = '█' * int(count / total * 30)
    print(f"    {label:10s}: {count:5,}  "
          f"({count/total*100:.1f}%)  {bar}")

# ============================================================
#  STEP 4 — TRAIN MODELS
# ============================================================
print("\n[4/6] Training Naive Bayes and SVM models ...")

le = LabelEncoder()
y  = le.fit_transform(df['sentiment_label'])

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_text'], y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"  ✓ Training samples : {len(X_train):,}")
print(f"  ✓ Testing samples  : {len(X_test):,}")

# ── Naive Bayes ───────────────────────────────────────────────
print("\n  Training Naive Bayes ...")
nb_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )),
    ('clf', MultinomialNB(alpha=0.5))
])
nb_pipeline.fit(X_train, y_train)
nb_pred = nb_pipeline.predict(X_test)
nb_acc  = accuracy_score(y_test, nb_pred)
print(f"  ✓ Naive Bayes Accuracy : {nb_acc*100:.2f}%")

# ── SVM ──────────────────────────────────────────────────────
print("\n  Training SVM ...")
svm_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True
    )),
    ('clf', LinearSVC(
        C=1.0,
        class_weight='balanced',
        max_iter=2000,
        random_state=RANDOM_STATE
    ))
])
svm_pipeline.fit(X_train, y_train)
svm_pred = svm_pipeline.predict(X_test)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"  ✓ SVM Accuracy         : {svm_acc*100:.2f}%")

class_names = list(le.classes_)

print(f"\n  ── Naive Bayes Full Report ──")
print(classification_report(
    y_test, nb_pred,
    target_names=class_names, digits=3
))

print(f"  ── SVM Full Report ──")
print(classification_report(
    y_test, svm_pred,
    target_names=class_names, digits=3
))

# Pick best model
if svm_acc >= nb_acc:
    best_model      = svm_pipeline
    best_model_name = 'SVM'
    best_pred       = svm_pred
    best_acc        = svm_acc
else:
    best_model      = nb_pipeline
    best_model_name = 'Naive Bayes'
    best_pred       = nb_pred
    best_acc        = nb_acc

print(f"  ★ Best model : {best_model_name} "
      f"({best_acc*100:.2f}% accuracy)")

# ============================================================
#  STEP 5 — PREDICT ON ALL ROWS & SAVE
# ============================================================
print("\n[5/6] Predicting sentiment for all rows ...")

all_preds        = best_model.predict(df['cleaned_text'])
df['sentiment']  = le.inverse_transform(all_preds)
df['model_used'] = best_model_name

output_df = df[[TEXT_COLUMN, 'cleaned_text',
                'sentiment', 'model_used']].copy()
output_df.to_csv(RESULTS_CSV, index=False)

final_dist = df['sentiment'].value_counts()
print(f"  ✓ Results saved to: {RESULTS_CSV}")
print(f"\n  Final Sentiment Breakdown:")
for label, count in final_dist.items():
    bar = '█' * int(count / len(df) * 30)
    print(f"    {label:10s}: {count:5,}  "
          f"({count/len(df)*100:.1f}%)  {bar}")

# ============================================================
#  STEP 6 — GENERATE CHARTS
# ============================================================
print("\n[6/6] Generating charts ...")

ordered_labels = [l for l in
                  ['positive', 'neutral', 'negative']
                  if l in final_dist.index]
ordered_counts = [final_dist[l] for l in ordered_labels]
ordered_colors = [COLORS[l]     for l in ordered_labels]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f'Sentiment Analysis Results  '
    f'({len(df):,} tweets  |  Best Model: {best_model_name})',
    fontsize=16, fontweight='bold',
    y=0.98, color='#2C3E50'
)
fig.patch.set_facecolor('#F8F9FA')

# ── Chart 1: Donut ───────────────────────────────────────────
ax1 = axes[0, 0]
ax1.set_facecolor('white')
wedges, texts, autotexts = ax1.pie(
    ordered_counts,
    labels=ordered_labels,
    colors=ordered_colors,
    autopct='%1.1f%%',
    startangle=90,
    wedgeprops=dict(width=0.5, edgecolor='white',
                    linewidth=2),
    textprops={'fontsize': 11}
)
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(10)
centre = plt.Circle((0, 0), 0.25, color='white')
ax1.add_artist(centre)
ax1.text(0, 0, f'{len(df):,}\ntweets',
         ha='center', va='center',
         fontsize=10, fontweight='bold',
         color='#2C3E50')
ax1.set_title('Overall Sentiment Distribution',
              fontsize=13, fontweight='bold',
              color='#2C3E50', pad=15)

# ── Chart 2: Bar Chart ───────────────────────────────────────
ax2 = axes[0, 1]
ax2.set_facecolor('white')
bars = ax2.bar(
    ordered_labels, ordered_counts,
    color=ordered_colors,
    edgecolor='white', linewidth=1.5,
    width=0.5
)
for bar, count in zip(bars, ordered_counts):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(ordered_counts) * 0.01,
        f'{count:,}',
        ha='center', va='bottom',
        fontweight='bold', fontsize=11,
        color='#2C3E50'
    )
ax2.set_title('Tweet Count by Sentiment',
              fontsize=13, fontweight='bold',
              color='#2C3E50', pad=15)
ax2.set_xlabel('Sentiment', fontsize=11)
ax2.set_ylabel('Number of Tweets', fontsize=11)
ax2.spines[['top', 'right']].set_visible(False)
ax2.yaxis.grid(True, linestyle='--',
               alpha=0.5, color='#BDC3C7')
ax2.set_axisbelow(True)

# ── Chart 3: Model Accuracy Comparison ───────────────────────
ax3 = axes[1, 0]
ax3.set_facecolor('white')
model_names = ['Naive Bayes', 'SVM']
accuracies  = [nb_acc * 100, svm_acc * 100]
bar_colors  = ['#3498DB', '#9B59B6']
bars2 = ax3.bar(
    model_names, accuracies,
    color=bar_colors,
    edgecolor='white', linewidth=1.5,
    width=0.4
)
for bar, acc in zip(bars2, accuracies):
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f'{acc:.2f}%',
        ha='center', va='bottom',
        fontweight='bold', fontsize=12,
        color='#2C3E50'
    )
ax3.set_title('Model Accuracy Comparison',
              fontsize=13, fontweight='bold',
              color='#2C3E50', pad=15)
ax3.set_ylabel('Accuracy (%)', fontsize=11)
ax3.set_ylim(0, 115)
ax3.spines[['top', 'right']].set_visible(False)
ax3.yaxis.grid(True, linestyle='--',
               alpha=0.5, color='#BDC3C7')
ax3.set_axisbelow(True)
best_idx = accuracies.index(max(accuracies))
bars2[best_idx].set_edgecolor('#F39C12')
bars2[best_idx].set_linewidth(3)
ax3.text(
    best_idx,
    accuracies[best_idx] / 2,
    '★ Best',
    ha='center', va='center',
    fontsize=11, color='white',
    fontweight='bold'
)

# ── Chart 4: Confusion Matrix ─────────────────────────────────
ax4 = axes[1, 1]
ax4.set_facecolor('white')
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(
    cm,
    annot=True, fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.5,
    linecolor='white',
    ax=ax4,
    cbar=False,
    annot_kws={'size': 12, 'weight': 'bold'}
)
ax4.set_title(
    f'Confusion Matrix — {best_model_name}',
    fontsize=13, fontweight='bold',
    color='#2C3E50', pad=15
)
ax4.set_xlabel('Predicted Label', fontsize=11)
ax4.set_ylabel('Actual Label', fontsize=11)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(CHART_FILE, dpi=150,
            bbox_inches='tight',
            facecolor='#F8F9FA')
plt.close()
print(f"  ✓ Charts saved to: {CHART_FILE}")

# ============================================================
#  DONE — FINAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("  ALL DONE! HERE IS YOUR SUMMARY")
print("="*60)
print(f"\n  Total tweets analyzed : {len(df):,}")
print(f"  Best model            : {best_model_name}")
print(f"  Best accuracy         : {best_acc*100:.2f}%")
print(f"  Naive Bayes accuracy  : {nb_acc*100:.2f}%")
print(f"  SVM accuracy          : {svm_acc*100:.2f}%")
print(f"\n  Sentiment Breakdown:")
for label in ordered_labels:
    count = final_dist[label]
    pct   = count / len(df) * 100
    print(f"    {label:10s}: {count:5,} tweets  ({pct:.1f}%)")
print(f"\n  Output files saved in → outputs/")
print(f"    sentiment_results.csv  — predictions for every tweet")
print(f"    sentiment_charts.png   — all 4 charts")
print("\n" + "="*60 + "\n")
