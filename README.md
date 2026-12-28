# Sentiment Analysis of Tweets

Classifies tweets as positive or negative.

## Dataset
NLTK `twitter_samples`: 5,000 positive and 5,000 negative tweets.

## Method
1. Remove links, handles, emoticons, stopwords (negations kept) and duplicates.
2. Tokenize with NLTK `TweetTokenizer`.
3. Convert text to TF-IDF features (1-2 word phrases).
4. Train Logistic Regression (80/20 split) and measure accuracy and F1.

## Run
    pip install -r requirements.txt
    python sentiment_analysis.py

## Results
See `results.txt`.

![Distribution](distribution.png)
![Confusion matrix](confusion_matrix.png)
![Top words](top_words.png)

## Insights
- TODO: accuracy and F1 score, and which class is predicted better.
- TODO: words that most strongly indicate positive and negative sentiment.
- TODO: one example where the model can fail (for example, sarcasm).

## Limitations
English tweets only, two classes (no neutral), and labels based on emoticons.
