import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import os

# Charger données social media
df = pd.read_csv("data/social_media.csv")
print(f"Posts chargés : {len(df)}")

# VADER
analyzer = SentimentIntensityAnalyzer()

def get_vader_sentiment(text):
    if pd.isna(text) or len(str(text)) < 3:
        return 0, "neutral"
    score = analyzer.polarity_scores(str(text))["compound"]
    if score > 0.05:
        return score, "positive"
    elif score < -0.05:
        return score, "negative"
    else:
        return score, "neutral"

df[["vader_score","vader_label"]] = df["title"].apply(
    lambda x: pd.Series(get_vader_sentiment(x))
)
print("\n=== Résultats VADER ===")
print(df["vader_label"].value_counts())
print("VADER terminé ✅")

# FinBERT
print("\nChargement FinBERT...")
finbert = pipeline("text-classification",
                   model="ProsusAI/finbert",
                   device=-1)
print("FinBERT chargé ✅")

def get_finbert_sentiment(text):
    if pd.isna(text) or len(str(text)) < 5:
        return 0.0, "neutral"
    try:
        result = finbert(str(text)[:512])[0]
        label = result["label"].lower()
        score = result["score"]
        if label == "positive":
            return score, "positive"
        elif label == "negative":
            return -score, "negative"
        else:
            return 0.0, "neutral"
    except:
        return 0.0, "neutral"

print("Analyse FinBERT en cours...")
df[["finbert_score","finbert_label"]] = df["title"].apply(
    lambda x: pd.Series(get_finbert_sentiment(x))
)

df.to_csv("data/social_sentiment.csv", index=False)
print("\n=== Résultats FinBERT ===")
print(df["finbert_label"].value_counts())
print("\nFichier sauvegardé ✅")