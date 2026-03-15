import requests
import pandas as pd
import os
from datetime import datetime, timedelta
import time

stocks = ["AAPL", "TSLA", "AMZN"]

# Plus de subreddits !
subreddits = [
    "wallstreetbets", "stocks", "investing",
    "StockMarket", "options", "Daytrading",
    "investing", "SecurityAnalysis", "finance",
    "algotrading", "pennystocks", "robinhood"
]

all_posts = []

date_fin = datetime.now()
date_debut = date_fin - timedelta(days=120)
after = int(date_debut.timestamp())
before = int(date_fin.timestamp())

for subreddit in subreddits:
    for ticker in stocks:
        print(f"Collecte r/{subreddit} — {ticker}...")
        total = 0
        current_before = before

        for page in range(10):  # 10 pages × 100 = 1000 max par ticker
            url = "https://arctic-shift.photon-reddit.com/api/posts/search"
            params = {
                "subreddit": subreddit,
                "title": ticker,
                "after": after,
                "before": current_before,
                "limit": 100
            }
            try:
                response = requests.get(url, params=params, timeout=15)
                data = response.json()
                posts = data.get("data", [])
                if not posts:
                    break
                for post in posts:
                    all_posts.append({
                        "stock": ticker,
                        "source": f"Reddit_r/{subreddit}",
                        "title": post.get("title", ""),
                        "text": post.get("selftext", "")[:200],
                        "score": post.get("score", 0),
                        "comments": post.get("num_comments", 0),
                        "date": datetime.fromtimestamp(
                            int(post.get("created_utc", 0))
                        ).strftime("%Y-%m-%d")
                    })
                total += len(posts)
                current_before = int(posts[-1].get("created_utc", 0))
                if len(posts) < 100:
                    break
                time.sleep(0.5)
            except Exception as e:
                print(f"Erreur : {e}")
                break

        print(f"  → {total} posts ")
        time.sleep(0.5)

# Temps réel
print("\nAjout posts temps réel...")
headers = {'User-Agent': 'Mozilla/5.0 StockSentiment/1.0'}
for subreddit in subreddits:
    for sort in ["hot", "new", "top"]:
        url = f"https://www.reddit.com/r/{subreddit}/{sort}.json?limit=100&t=month"
        try:
            response = requests.get(url, headers=headers, timeout=10)
            data = response.json()
            for post in data["data"]["children"]:
                p = post["data"]
                content = f"{p.get('title','')} {p.get('selftext','')}"
                for ticker in stocks:
                    if ticker in content.upper():
                        all_posts.append({
                            "stock": ticker,
                            "source": f"Reddit_realtime",
                            "title": p.get("title", ""),
                            "text": p.get("selftext", "")[:200],
                            "score": p.get("score", 0),
                            "comments": p.get("num_comments", 0),
                            "date": datetime.fromtimestamp(
                                p.get("created_utc", 0)
                            ).strftime("%Y-%m-%d")
                        })
        except:
            pass

os.makedirs("data", exist_ok=True)
df = pd.DataFrame(all_posts).drop_duplicates(subset=["title"])
df.to_csv("data/social_media.csv", index=False)
print(f"\nTotal : {len(df)} posts ")
print(df["stock"].value_counts())



