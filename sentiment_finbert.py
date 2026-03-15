import pandas as pd
from transformers import pipeline
import os

print("Chargement FinBERT...")
finbert = pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    tokenizer="ProsusAI/finbert",
    device=-1
)
print("FinBERT chargé ")

df = pd.read_csv("data/news_vader.csv")
print(f"Données chargées : {len(df)} articles")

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

df.to_csv("data/news_finbert.csv", index=False)
print("\n=== Résultats FinBERT ===")
print(df["finbert_label"].value_counts())
print("Fichier sauvegardé ")



