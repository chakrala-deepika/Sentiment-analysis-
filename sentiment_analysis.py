"""Sentiment analysis of tweets: cleaning, tokenization, TF-IDF + Logistic Regression."""
import re

import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords, twitter_samples
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

nltk.download("twitter_samples", quiet=True)
nltk.download("stopwords", quiet=True)

# 1. Load data
pos = twitter_samples.strings("positive_tweets.json")
neg = twitter_samples.strings("negative_tweets.json")
df = pd.DataFrame({"text": pos + neg, "label": [1] * len(pos) + [0] * len(neg)})
print("Raw rows:", len(df))

# 2. Clean and tokenize
# Negations are kept because "not good" differs from "good".
stop = set(stopwords.words("english")) - {"no", "not", "nor"}
tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)


def clean(text):
    text = re.sub(r"http\S+|^RT\s+", "", text)
    # isalpha() also removes emoticons. The dataset was labelled using them,
    # so keeping them would leak the answer to the model.
    return " ".join(t for t in tokenizer.tokenize(text) if t.isalpha() and t not in stop)


df["clean"] = df["text"].apply(clean)
df = df[df["clean"] != ""].drop_duplicates(subset="clean")
print("Rows after cleaning:", len(df))

# 3. Train and evaluate
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
pred = model.predict(X_test)

report = (
    f"Accuracy: {accuracy_score(y_test, pred):.4f}\n"
    f"F1 score: {f1_score(y_test, pred):.4f}\n\n"
    + classification_report(y_test, pred, target_names=["Negative", "Positive"])
)
print(report)
with open("results.txt", "w") as f:
    f.write(report)

# 4. Charts
df["label"].map({0: "Negative", 1: "Positive"}).value_counts().plot(kind="bar", rot=0)
plt.title("Sentiment distribution")
plt.ylabel("Tweets")
plt.tight_layout()
plt.savefig("distribution.png")
plt.close()

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Negative", "Positive"])
plt.title("Confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

words = model[0].get_feature_names_out()
weights = pd.Series(model[1].coef_[0], index=words).sort_values()
pd.concat([weights.head(10), weights.tail(10)]).plot(kind="barh", figsize=(8, 6))
plt.title("Top negative (below 0) and positive (above 0) words")
plt.tight_layout()
plt.savefig("top_words.png")
plt.close()

# 5. Model inference on new text
samples = ["I love this product, it works great", "Worst service ever, very disappointed"]
for s, p in zip(samples, model.predict([clean(s) for s in samples])):
    print(f"{s!r} -> {'Positive' if p else 'Negative'}")
