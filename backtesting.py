import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os

os.makedirs("figures", exist_ok=True)

# Charger prix TSLA
ticker = "TSLA"
prices = yf.download(ticker, start="2025-01-01",
                     end="2026-02-22", auto_adjust=True)
prices.columns = [col[0] if isinstance(col, tuple)
                  else col for col in prices.columns]
prices = prices.reset_index()
prices["date"] = pd.to_datetime(prices["Date"]).dt.date

# Charger sentiment
df = pd.read_csv("data/news_finbert.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date
daily = df[df["stock"]==ticker].groupby("date").agg(
    finbert_mean=("finbert_score","mean")
).reset_index()

# Merger
merged = prices.merge(daily, on="date", how="left").fillna(0)
merged = merged.sort_values("date").reset_index(drop=True)

print(f"Nombre de jours : {len(merged)}")
print(f"Jours avec sentiment : {(merged['finbert_mean']!=0).sum()}")

# Backtesting
capital = 10000
cash = capital
shares = 0
portfolio_sentiment = []
portfolio_buyhold = []

for i in range(len(merged)):
    price = float(merged["Close"].iloc[i])
    sentiment = float(merged["finbert_mean"].iloc[i])

    if sentiment > 0.05 and cash > price:
        shares = cash // price
        cash -= shares * price
    elif sentiment < -0.05 and shares > 0:
        cash += shares * price
        shares = 0

    total = cash + shares * price
    portfolio_sentiment.append(total)
    portfolio_buyhold.append(
        capital * (price / float(merged["Close"].iloc[0]))
    )

# Graphique
plt.figure(figsize=(12,6))
plt.plot(portfolio_sentiment, label="Sentiment Strategy",
         color="blue", linewidth=2)
plt.plot(portfolio_buyhold, label="Buy & Hold",
         color="orange", linewidth=2, linestyle="--")
plt.title("Portfolio: Sentiment Strategy vs Buy-and-Hold (TSLA)")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("figures/backtesting.png", dpi=300)
plt.show()

roi_s = (portfolio_sentiment[-1]-capital)/capital*100
roi_bh = (portfolio_buyhold[-1]-capital)/capital*100
sharpe = np.mean(np.diff(portfolio_sentiment)) / \
         (np.std(np.diff(portfolio_sentiment))+0.0001) * np.sqrt(252)
max_dd = min(portfolio_sentiment)/capital*100 - 100

print(f"\n=== Backtesting Results ===")
print(f"ROI Sentiment Strategy : {roi_s:.2f}%")
print(f"ROI Buy & Hold         : {roi_bh:.2f}%")
print(f"Sharpe Ratio           : {sharpe:.2f}")
print(f"Max Drawdown           : {max_dd:.2f}%")