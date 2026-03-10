import finnhub
import pandas as pd
import os
from datetime import datetime, timedelta
import time

# Mets ta vraie API key ici
API_KEY = "d6d9jm9r01qgk7ml3qbgd6d9jm9r01qgk7ml3qc0"

client = finnhub.Client(api_key=API_KEY)

stocks = ["AAPL", "TSLA", "AMZN"]
all_news = []

# Date aujourd'hui et il y a 30 jours
date_fin = datetime.now().strftime("%Y-%m-%d")
date_debut = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

for ticker in stocks:
    print(f"Collecte news {ticker}...")
    
    # News financières
    news = client.company_news(ticker, 
                                _from=date_debut, 
                                to=date_fin)
    for article in news:
        all_news.append({
            "title": article["headline"],
            "date": datetime.fromtimestamp(article["datetime"]),
            "stock": ticker,
            "source": article["source"],
            "type": "financial_news"
        })
    print(f"{ticker} : {len(news)} articles ✅")
    time.sleep(1)

os.makedirs("data", exist_ok=True)
df = pd.DataFrame(all_news)
df.to_csv("data/finnhub_news.csv", index=False)
print(f"\nTotal : {len(df)} articles sauvegardés ✅")
print(df.head())