# risk_predictor.py

import pandas as pd
import numpy as np
import joblib
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
import os

os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text


df_negative = pd.read_csv('data/negative_events.csv', encoding='utf-8')
df_positive = pd.read_csv('data/positive_events.csv', encoding='utf-8')
sentiment_data = pd.read_csv('data/sentiment_training.csv', encoding='utf-8')


vectorizer_sentiment = TfidfVectorizer(max_features=200, ngram_range=(1,2))
X_sentiment = vectorizer_sentiment.fit_transform(sentiment_data['text'])

sentiment_model = LogisticRegression(max_iter=1000, class_weight='balanced')
sentiment_model.fit(X_sentiment, sentiment_data['sentiment'])

# NEGATIVE MODELS
neg_vec = TfidfVectorizer(max_features=100, ngram_range=(1,2))
neg_X = neg_vec.fit_transform(df_negative['event_description'])

negative_stock_model = RandomForestRegressor(n_estimators=100, random_state=42)
negative_stock_model.fit(neg_X, df_negative['stock_impact_percent'])

negative_neg_model = RandomForestRegressor(n_estimators=100, random_state=42)
negative_neg_model.fit(neg_X, df_negative['negative_reviews_increase'])

negative_pos_model = RandomForestRegressor(n_estimators=100, random_state=42)
negative_pos_model.fit(neg_X, df_negative['positive_reviews_increase'])

knn_negative = NearestNeighbors(n_neighbors=3, metric='cosine')
knn_negative.fit(neg_X)

# POSITIVE MODELS
if len(df_positive) > 0:
    pos_vec = TfidfVectorizer(max_features=100, ngram_range=(1,2))
    pos_X = pos_vec.fit_transform(df_positive['event_description'])

    positive_stock_model = RandomForestRegressor(n_estimators=100, random_state=42)
    positive_stock_model.fit(pos_X, df_positive['stock_impact_percent'])

    positive_neg_model = RandomForestRegressor(n_estimators=100, random_state=42)
    positive_neg_model.fit(pos_X, df_positive['negative_reviews_increase'])

    positive_pos_model = RandomForestRegressor(n_estimators=100, random_state=42)
    positive_pos_model.fit(pos_X, df_positive['positive_reviews_increase'])

    knn_positive = NearestNeighbors(n_neighbors=3, metric='cosine')
    knn_positive.fit(pos_X)
else:
    pos_vec = None


# =========================
# SENTIMENT FUNCTION
# =========================
def get_sentiment(text):
    clean = clean_text(text)
    vec = vectorizer_sentiment.transform([clean])
    pred = sentiment_model.predict(vec)[0]
    prob = max(sentiment_model.predict_proba(vec)[0])
    return pred, float(prob * 100)


# =========================
# MAIN PREDICT FUNCTION (WEB READY)
# =========================
def predict_impact(news_text):
    clean_news = clean_text(news_text)

    sentiment, confidence = get_sentiment(news_text)

    # choose model
    if sentiment == 'negative':
        vec = neg_vec
        stock_model = negative_stock_model
        neg_model = negative_neg_model
        pos_model = negative_pos_model
        df_use = df_negative
        knn = knn_negative
    else:
        if pos_vec is not None:
            vec = pos_vec
            stock_model = positive_stock_model
            neg_model = positive_neg_model
            pos_model = positive_pos_model
            df_use = df_positive
            knn = knn_positive
        else:
            vec = neg_vec
            stock_model = negative_stock_model
            neg_model = negative_neg_model
            pos_model = negative_pos_model
            df_use = df_negative
            knn = knn_negative

    x = vec.transform([clean_news])

    stock_pred = float(stock_model.predict(x)[0])
    negative_pred = float(neg_model.predict(x)[0])
    positive_pred = float(pos_model.predict(x)[0])

    # threat level
    threat = 0
    if stock_pred < -5: threat += 3
    elif stock_pred < -2: threat += 2
    elif stock_pred < 0: threat += 1

    if negative_pred > 100: threat += 3
    elif negative_pred > 50: threat += 2
    elif negative_pred > 20: threat += 1

    if threat >= 5:
        threat_level = "КРИТИЧЕСКИЙ"
    elif threat >= 3:
        threat_level = "ВЫСОКИЙ"
    elif threat >= 1:
        threat_level = "СРЕДНИЙ"
    else:
        threat_level = "НИЗКИЙ"

    # similar events
    distances, indices = knn.kneighbors(x)
    similar_events = []

    for i in indices[0]:
        e = df_use.iloc[i]
        similar_events.append({
            "desc": str(e['event_description'])[:120],
            "stock": float(e['stock_impact_percent'])
        })

    # ===== SAVE GRAPH =====
    plt.figure(figsize=(8,5))
    plt.bar(["Stock", "Neg", "Pos"], [stock_pred, negative_pred, positive_pred])
    plt.title("Prediction")
    path = "static/prediction.png"
    plt.savefig(path)
    plt.close()

    return {
    "sentiment": sentiment,
    "confidence": confidence,
    "stock_impact": stock_pred,
    "negative_reviews": negative_pred,
    "positive_reviews": positive_pred,
    "threat_level": threat_level,
    "graph": path
    }
def predict_impact_api(news_text):
    clean_news = clean_text(news_text)

    sentiment, confidence = get_sentiment(news_text)

    if sentiment == 'negative':
        vectorizer_use = neg_vec
        stock_model_use = negative_stock_model
        neg_reviews_model = negative_neg_model
        pos_reviews_model = negative_pos_model
        df_use = df_negative
        knn_use = knn_negative
    else:
        vectorizer_use = pos_vec if positive_stock_model else neg_vec
        stock_model_use = positive_stock_model if positive_stock_model else negative_stock_model
        neg_reviews_model = positive_neg_model if positive_stock_model else negative_neg_model
        pos_reviews_model = positive_pos_model if positive_stock_model else negative_pos_model
        df_use = df_positive if positive_stock_model else df_negative
        knn_use = knn_positive if positive_stock_model else knn_negative

    news_vector = vectorizer_use.transform([clean_news])

    stock_pred = float(stock_model_use.predict(news_vector)[0])
    negative_pred = float(neg_reviews_model.predict(news_vector)[0])
    positive_pred = float(pos_reviews_model.predict(news_vector)[0])

    distances, indices = knn_use.kneighbors(news_vector)

    similar = []
    for i in indices[0]:
        similar.append({
            "text": df_use.iloc[i]["event_description"],
            "stock": float(df_use.iloc[i]["stock_impact_percent"]),
            "neg": float(df_use.iloc[i]["negative_reviews_increase"]),
            "pos": float(df_use.iloc[i]["positive_reviews_increase"])
        })

    return {
        "sentiment": sentiment,
        "confidence": float(confidence),
        "stock": stock_pred,
        "negative": negative_pred,
        "positive": positive_pred,
        "similar": similar
    }