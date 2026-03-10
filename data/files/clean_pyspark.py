from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lower, trim, regexp_replace,
    to_date, when, isnan
)
import os

# Initialiser Spark
spark = SparkSession.builder \
    .appName("SentimentDataCleaning") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✅ Spark initialisé")

os.makedirs("data/cleaned", exist_ok=True)

# ═══════════════════════════════════════════
# 1 — Nettoyage Financial News
# ═══════════════════════════════════════════
print("\n📰 Nettoyage Financial News...")
df_news = spark.read.csv("data/news_finbert.csv",
                          header=True, inferSchema=True)

print(f"Avant nettoyage : {df_news.count()} lignes")

df_news_clean = df_news \
    .dropDuplicates(["headline"]) \
    .dropna(subset=["headline", "stock", "date"]) \
    .withColumn("headline", trim(regexp_replace(
        lower(col("headline")), r"[^a-zA-Z0-9\s]", " "))) \
    .withColumn("date", to_date(col("date"))) \
    .withColumn("finbert_score", when(
        col("finbert_score").isNull(), 0.0
    ).otherwise(col("finbert_score"))) \
    .withColumn("vader_score", when(
        col("vader_score").isNull(), 0.0
    ).otherwise(col("vader_score"))) \
    .filter(col("headline") != "") \
    .filter(col("stock").isin(["AAPL", "TSLA", "AMZN"]))

print(f"Après nettoyage : {df_news_clean.count()} lignes")

# Distribution sentiment
print("\nDistribution FinBERT — Financial News :")
df_news_clean.groupBy("finbert_label").count().show()

print("Distribution par stock :")
df_news_clean.groupBy("stock").count().show()

df_news_clean.toPandas().to_csv(
    "data/cleaned/news_cleaned.csv", index=False)
print("✅ Financial News nettoyé sauvegardé")

# ═══════════════════════════════════════════
# 2 — Nettoyage Social Media Reddit
# ═══════════════════════════════════════════
print("\n📱 Nettoyage Social Media Reddit...")
df_social = spark.read.csv("data/social_sentiment.csv",
                            header=True, inferSchema=True)

print(f"Avant nettoyage : {df_social.count()} lignes")

df_social_clean = df_social \
    .dropDuplicates(["title"]) \
    .dropna(subset=["title", "stock", "date"]) \
    .withColumn("title", trim(regexp_replace(
        lower(col("title")), r"[^a-zA-Z0-9\s]", " "))) \
    .withColumn("date", to_date(col("date"))) \
    .withColumn("finbert_score", when(
        col("finbert_score").isNull(), 0.0
    ).otherwise(col("finbert_score"))) \
    .withColumn("vader_score", when(
        col("vader_score").isNull(), 0.0
    ).otherwise(col("vader_score"))) \
    .filter(col("title") != "") \
    .filter(col("stock").isin(["AAPL", "TSLA", "AMZN"]))

print(f"Après nettoyage : {df_social_clean.count()} lignes")

print("\nDistribution FinBERT — Social Media :")
df_social_clean.groupBy("finbert_label").count().show()

print("Distribution par stock :")
df_social_clean.groupBy("stock").count().show()

df_social_clean.toPandas().to_csv(
    "data/cleaned/social_cleaned.csv", index=False)
print("✅ Social Media nettoyé sauvegardé")

# ═══════════════════════════════════════════
# 3 — Résumé final
# ═══════════════════════════════════════════
print("\n" + "="*50)
print("RÉSUMÉ NETTOYAGE PYSPARK")
print("="*50)
print(f"Financial News : {df_news_clean.count()} articles ✅")
print(f"Social Media   : {df_social_clean.count()} posts ✅")
print(f"Total          : {df_news_clean.count() + df_social_clean.count()} données ✅")

spark.stop()
print("\n✅ Spark arrêté — Nettoyage terminé !")