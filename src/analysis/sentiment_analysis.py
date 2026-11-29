"""Score processed English text and preserve explicit source-label polarity."""
from textblob import TextBlob


def extract_sentiment_textblob(text):
    score = TextBlob(text).sentiment.polarity
    if score > 0:
        return score, "Positive"
    if score < 0:
        return score, "Negative"
    return score, "Neutral"


def extract_sentiment_from_dataset(row):
    # Other source labels name emotions without a supplied numeric polarity.
    return {"positive": 1, "neutral": 0, "negative": -1}.get(str(row["Sentiment"]).casefold())
