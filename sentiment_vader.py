import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

analyzer = SentimentIntensityAnalyzer()
df = pd.read_csv("data/finnhub_news.csv")
print(f"Données chargées : {len(df)} articles")

def get_vader_sentiment(text):
    if pd.isna(text):
        return 0, "neutral"
    score = analyzer.polarity_scores(str(text))["compound"]
    if score > 0.05:
        label = "positive"
    elif score < -0.05:
        label = "negative"
    else:
        label = "neutral"
    return score, label

df[["vader_score","vader_label"]] = df["title"].apply(
    lambda x: pd.Series(get_vader_sentiment(x))
)

df.to_csv("data/news_vader.csv", index=False)
print("\n=== Résultats VADER ===")
print(df["vader_label"].value_counts())
print("Fichier sauvegardé ")



