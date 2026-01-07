# ================================
# SENTIMENT ANALYSIS USING NLP
# ================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


data = {
    "review": [
        "The product quality is amazing",
        "Worst experience ever",
        "I love this movie",
        "This is a terrible product",
        "Absolutely fantastic service",
        "Very bad and disappointing",
        "I am extremely happy with this",
        "I will never buy this again"
    ],
    "sentiment": [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)

print("Dataset loaded successfully!")
print(df.head())
X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print("\nConverting text to numerical features using TF-IDF...")

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print("Training Logistic Regression model...")

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

print("Model training completed!")
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
while True:
    user_review = input("\nEnter a review (or type 'exit'): ")

    if user_review.lower() == "exit":
        print("Exiting Sentiment Analysis Program.")
        break

    review_tfidf = vectorizer.transform([user_review])
    prediction = model.predict(review_tfidf)

    if prediction[0] == 1:
        print("Predicted Sentiment: POSITIVE")
    else:
        print("Predicted Sentiment: NEGATIVE")
