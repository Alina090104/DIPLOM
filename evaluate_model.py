import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Загрузка данных
print("📂 Загрузка данных...")
sentiment_data = pd.read_csv('data/sentiment_training.csv', encoding='utf-8')

# Предобработка
def clean_text(text):
    import re
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

sentiment_data['clean_text'] = sentiment_data['text'].apply(clean_text)

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    sentiment_data['clean_text'], 
    sentiment_data['sentiment'], 
    test_size=0.2, 
    random_state=42,
    stratify=sentiment_data['sentiment']
)

print(f"✅ Обучающая выборка: {len(X_train)} примеров")
print(f"✅ Тестовая выборка: {len(X_test)} примеров")

# Векторизация
print("\n🔄 Векторизация TF-IDF...")
vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Обучение модели
print("\n🤖 Обучение модели Logistic Regression...")
model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train_vec, y_train)

# Прогноз
print("\n📊 Генерация прогнозов...")
y_pred = model.predict(X_test_vec)

# Метрики
print("\n" + "="*60)
print("📈 МЕТРИКИ КАЧЕСТВА КЛАССИФИКАТОРА")
print("="*60)
print(f"\n🎯 Общая точность (Accuracy): {accuracy_score(y_test, y_pred):.4f} ({accuracy_score(y_test, y_pred)*100:.2f}%)")
print("\n📋 Classification Report:")
print("-" * 60)
print(classification_report(y_test, y_pred, digits=4))

# Матрица ошибок
print("\n📊 Confusion Matrix:")
print("-" * 60)
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Визуализация матрицы ошибок
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix - Sentiment Analysis')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('static/confusion_matrix.png', dpi=300)
print("\n✅ Матрица ошибок сохранена в 'static/confusion_matrix.png'")

print("\n" + "="*60)
print("✅ Оценка завершена успешно!")
print("="*60)