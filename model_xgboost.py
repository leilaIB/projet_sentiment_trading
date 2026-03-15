import pandas as pd
import numpy as np
import yfinance as yf
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("data/news_finbert.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date

daily = df.groupby(["date","stock"]).agg(
    vader_mean=("vader_score","mean"),
    finbert_mean=("finbert_score","mean"),
    count=("title","count")
).reset_index()

results = []
for ticker in ["AAPL","TSLA","AMZN"]:
    prices = yf.download(ticker,
                         start="2025-01-01",
                         end="2026-02-22",
                         auto_adjust=True)
    
    # FIX — aplatir les colonnes multi-niveaux
    prices.columns = [col[0] if isinstance(col, tuple) 
                      else col for col in prices.columns]
    
    prices["return"] = prices["Close"].pct_change()
    prices["target"] = (prices["return"].shift(-1) > 0).astype(int)
    delta = prices["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    prices["RSI"] = 100 - (100 / (1 + gain/loss))
    prices["stock"] = ticker
    prices["date"] = pd.to_datetime(prices.index).date
    prices = prices.reset_index(drop=True)
    
    sub = daily[daily["stock"]==ticker]
    merged = prices.merge(sub, on="date", how="left").fillna(0)
    results.append(merged)

df_model = pd.concat(results).dropna()
features = ["vader_mean","finbert_mean","RSI","count"]
X = df_model[features]
y = df_model["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("=== XGBoost Results ===")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")