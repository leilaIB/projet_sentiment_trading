import yfinance as yf
import pandas as pd
import os

stocks = ["AAPL", "TSLA", "AMZN"]
os.makedirs("data", exist_ok=True)

for ticker in stocks:
    print(f"Collecte prix {ticker}...")
    df = yf.download(ticker, start="2025-01-01", 
                     end="2026-02-22")
    df["ticker"] = ticker
    df.to_csv(f"data/prices_{ticker}.csv")
    print(f"{ticker} : {len(df)} jours ✅")

print("\nPrix boursiers sauvegardés ✅")