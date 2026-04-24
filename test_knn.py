import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# 1. Загружаем данные (берём негативную ветку как пример)
df_use = pd.read_csv('data/negative_events.csv', encoding='utf-8')

# 2. Векторизуем описания событий (параметры как в risk_predictor.py)
vec = TfidfVectorizer(max_features=100, ngram_range=(1,2))
X_events = vec.fit_transform(df_use['event_description'])

# 3. Обучаем KNN-индекс
knn = NearestNeighbors(n_neighbors=3, metric='cosine')
knn.fit(X_events)

# 4. Тестовый запрос
test_news = "Массовый сбой в работе мобильного приложения вызвал жалобы клиентов"
clean = clean_text(test_news)
test_vec = vec.transform([clean])

# 5. Получаем соседей
distances, indices = knn.kneighbors(test_vec)

# 6. Формируем вывод для скриншота
print("="*75)
print("🔍 РЕЗУЛЬТАТ ПОИСКА ИСТОРИЧЕСКИХ АНАЛОГОВ (KNN)")
print("="*75)
print(f"📝 Запрос: \"{test_news}\"")
print(f"📊 Метрика: косинусное расстояние")
print("-" * 75)

for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
    sim = 1.0 - dist
    e = df_use.iloc[idx]
    print(f"📌 Аналог #{i+1} | Сходство: {sim:.2%} | Дистанция: {dist:.4f}")
    print(f"   Текст: {e['event_description']}")
    print(f"   Акции: {e['stock_impact_percent']}% | Негатив: +{e['negative_reviews_increase']}% | Позитив: +{e['positive_reviews_increase']}%")
    print("-" * 75)




