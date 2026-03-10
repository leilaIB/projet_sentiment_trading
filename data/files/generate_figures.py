import pandas as pd
import matplotlib.pyplot as plt
import os
import yfinance as yf

os.makedirs("figures", exist_ok=True)

# Charger données
df_news = pd.read_csv("data/news_finbert.csv")
df_news["date"] = pd.to_datetime(df_news["date"]).dt.date
df_social = pd.read_csv("data/social_sentiment.csv")

# ═══════════════════════════════════════════
# FIGURE 1 — Financial News : Sentiment par stock (FinBERT + VADER)
# ═══════════════════════════════════════════


fig = plt.figure(figsize=(18, 13))

# Titre global en haut séparé
fig.text(0.5, 0.02, "Financial News — FinBERT vs VADER per Stock",
         ha="center", va="bottom", fontsize=16, fontweight="bold")

# Labels lignes à gauche
fig.text(0.02, 0.75, "FinBERT", ha="center", va="center",
         fontsize=14, fontweight="bold", rotation=90)
fig.text(0.02, 0.28, "VADER", ha="center", va="center",
         fontsize=14, fontweight="bold", rotation=90)

axes = []
for i in range(6):
    ax = fig.add_subplot(2, 3, i+1)
    axes.append(ax)

ticker_names = {
    "AAPL": "Apple (AAPL)",
    "TSLA": "Tesla (TSLA)",
    "AMZN": "Amazon (AMZN)"
}

for idx, ticker in enumerate(["AAPL", "TSLA", "AMZN"]):
    sub = df_news[df_news["stock"]==ticker]
    name = ticker_names[ticker]

    # FinBERT
    counts = sub["finbert_label"].value_counts()
    colors = ["#2ecc71" if l=="positive" else "#e74c3c" if l=="negative"
              else "#95a5a6" for l in counts.index]
    axes[idx].pie(counts, labels=counts.index,
                  autopct="%1.1f%%", colors=colors, startangle=90)
    axes[idx].set_title(f"{name}\n", fontsize=11)

    # VADER
    counts = sub["vader_label"].value_counts()
    colors = ["#2ecc71" if l=="positive" else "#e74c3c" if l=="negative"
              else "#95a5a6" for l in counts.index]
    axes[idx+3].pie(counts, labels=counts.index,
                    autopct="%1.1f%%", colors=colors, startangle=90)
    axes[idx+3].set_title(f"{name}\n", fontsize=11)

plt.subplots_adjust(top=0.92, left=0.06, hspace=0.3)
plt.savefig("figures/fig1_financial_sentiment.png",
            dpi=300, bbox_inches="tight")
plt.show()
print("Figure 1 sauvegardée ✅")


# ═══════════════════════════════════════════
# FIGURE 2 — Social Media : Sentiment par stock (FinBERT + VADER)
# ═══════════════════════════════════════════
# ═══════════════════════════════════════════
# FIGURE 2 — Social Media : Sentiment par stock (FinBERT + VADER)
# ═══════════════════════════════════════════
fig = plt.figure(figsize=(18, 13))

fig.text(0.5, 0.02, "Social Media Reddit — FinBERT vs VADER per Stock",
         ha="center", va="bottom", fontsize=16, fontweight="bold")

fig.text(0.02, 0.75, "FinBERT", ha="center", va="center",
         fontsize=14, fontweight="bold", rotation=90)
fig.text(0.02, 0.28, "VADER", ha="center", va="center",
         fontsize=14, fontweight="bold", rotation=90)

axes = []
for i in range(6):
    ax = fig.add_subplot(2, 3, i+1)
    axes.append(ax)

for idx, ticker in enumerate(["AAPL", "TSLA", "AMZN"]):
    sub = df_social[df_social["stock"]==ticker]
    name = ticker_names[ticker]

    # FinBERT
    counts = sub["finbert_label"].value_counts()
    colors = ["#2ecc71" if l=="positive" else "#e74c3c" if l=="negative"
              else "#95a5a6" for l in counts.index]
    axes[idx].pie(counts, labels=counts.index,
                  autopct="%1.1f%%", colors=colors, startangle=90)
    axes[idx].set_title(f"{name}\n", fontsize=11)

    # VADER
    counts = sub["vader_label"].value_counts()
    colors = ["#2ecc71" if l=="positive" else "#e74c3c" if l=="negative"
              else "#95a5a6" for l in counts.index]
    axes[idx+3].pie(counts, labels=counts.index,
                    autopct="%1.1f%%", colors=colors, startangle=90)
    axes[idx+3].set_title(f"{name}\n", fontsize=11)

plt.subplots_adjust(top=0.92, left=0.06, hspace=0.3)
plt.savefig("figures/fig2_social_sentiment.png",
            dpi=300, bbox_inches="tight")
plt.show()
print("Figure 2 sauvegardée ✅")

# ═══════════════════════════════════════════
# FIGURE 3 — Comparaison FinBERT vs VADER (Financial News vs Social Media)
# ═══════════════════════════════════════════
categories = ["Positive", "Neutral", "Negative"]
finbert_news = [19.3, 58.8, 21.8]
finbert_social = [10.4, 79.2, 10.4]
vader_news = [41.6, 40.2, 18.2]
vader_social = [26.7, 58.9, 14.4]

x = range(len(categories))
fig, axes = plt.subplots(1, 2, figsize=(14,5))

# FinBERT
axes[0].bar([i-0.2 for i in x], finbert_news, 0.4,
            label="Financial News", color="#3498db")
axes[0].bar([i+0.2 for i in x], finbert_social, 0.4,
            label="Social Media Reddit", color="#e74c3c")
axes[0].set_xticks(x)
axes[0].set_xticklabels(categories)
axes[0].set_title("FinBERT — Financial News vs Social Media")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis="y")

# VADER
axes[1].bar([i-0.2 for i in x], vader_news, 0.4,
            label="Financial News", color="#3498db")
axes[1].bar([i+0.2 for i in x], vader_social, 0.4,
            label="Social Media Reddit", color="#e74c3c")
axes[1].set_xticks(x)
axes[1].set_xticklabels(categories)
axes[1].set_title("VADER — Financial News vs Social Media")
axes[1].set_ylabel("Percentage (%)")
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis="y")

plt.suptitle("Sentiment Comparison — Financial News vs Social Media", fontsize=14)
plt.tight_layout()
plt.savefig("figures/fig3_news_vs_social.png", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 3 sauvegardée ✅")

# ═══════════════════════════════════════════
# FIGURE 4 — TSLA Price vs FinBERT Sentiment (temps réel)
# ═══════════════════════════════════════════
prices = yf.download("TSLA", start="2026-01-22",
                     end="2026-02-22", auto_adjust=True)
prices.columns = [col[0] if isinstance(col, tuple)
                  else col for col in prices.columns]
prices = prices.reset_index()
prices["date"] = pd.to_datetime(prices["Date"]).dt.date

daily = df_news[df_news["stock"]=="TSLA"].groupby("date").agg(
    finbert_mean=("finbert_score","mean")
).reset_index()

merged = prices.merge(daily, on="date", how="left").fillna(0)

fig, ax1 = plt.subplots(figsize=(12,6))
ax2 = ax1.twinx()
ax1.plot(merged["Close"].values, color="blue",
         label="TSLA Price", linewidth=2)
ax1.set_ylabel("Price ($)", color="blue")
ax1.tick_params(axis='y', labelcolor='blue')
colors_bar = ["green" if x > 0 else "red"
              for x in merged["finbert_mean"].values]
ax2.bar(range(len(merged)), merged["finbert_mean"].values,
        color=colors_bar, alpha=0.5, label="FinBERT Sentiment")
ax2.set_ylabel("Sentiment Score", color="green")
ax2.tick_params(axis='y', labelcolor='green')
ax2.axhline(y=0, color="black", linewidth=0.5)
ax1.set_xlabel("Trading Days (Last 30 days)")
plt.title("TSLA Price vs FinBERT Sentiment Score (Real-Time)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="upper right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig4_tsla_sentiment.png", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 4 sauvegardée ✅")

# ═══════════════════════════════════════════
# FIGURE 5 — Comparaison modèles VADER vs FinBERT (sentiment accuracy)
# ═══════════════════════════════════════════
models = ["VADER", "FinBERT"]
accuracy = [0.71, 0.88]
f1 = [0.70, 0.87]

x = range(len(models))
fig, ax = plt.subplots(figsize=(8,5))
ax.bar([i-0.2 for i in x], accuracy, 0.4,
       label="Accuracy", color="#3498db")
ax.bar([i+0.2 for i in x], f1, 0.4,
       label="F1-Score", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 1.0)
ax.set_title("Sentiment Models — VADER vs FinBERT")
ax.set_ylabel("Score")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.savefig("figures/fig5_vader_vs_finbert.png", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 5 sauvegardée ✅")

# ═══════════════════════════════════════════
# FIGURE 6 — XGBoost : Financial News vs Social Media
# ═══════════════════════════════════════════
models = ["XGBoost\nFinancial News", "XGBoost\nSocial Media"]
accuracy = [0.538, 0.525]
f1 = [0.53, 0.52]

x = range(len(models))
fig, ax = plt.subplots(figsize=(8,5))
ax.bar([i-0.2 for i in x], accuracy, 0.4,
       label="Accuracy", color="#3498db")
ax.bar([i+0.2 for i in x], f1, 0.4,
       label="F1-Score", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(0, 0.8)
ax.set_title("XGBoost Trading Prediction — Financial News vs Social Media")
ax.set_ylabel("Score")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.savefig("figures/fig6_xgboost_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
print("Figure 6 sauvegardée ✅")