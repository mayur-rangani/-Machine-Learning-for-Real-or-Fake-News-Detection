
import pandas as pd
import numpy as np
import fasttext

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"].astype(str)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train.str.lower().to_csv(
    "news.txt", index=False, header=False
)

fasttext_model = fasttext.train_unsupervised(
    "news.txt",
    model="skipgram",
    dim=100,
    epoch=10
)

X_train_vectors = []
X_test_vectors = []

for article in X_train:
    words = article.lower().split()
    word_vectors = []

    for word in words:
        word_vectors.append(
            fasttext_model.get_word_vector(word)
        )

    X_train_vectors.append(np.mean(word_vectors, axis=0))

for article in X_test:
    words = article.lower().split()
    word_vectors = []

    for word in words:
        word_vectors.append(
            fasttext_model.get_word_vector(word)
        )

    X_test_vectors.append(np.mean(word_vectors, axis=0))

X_train_fasttext = np.array(X_train_vectors)
X_test_fasttext = np.array(X_test_vectors)

fasttext_classifier = LogisticRegression(max_iter=1000)

fasttext_classifier.fit(X_train_fasttext, y_train)

fasttext_pred = fasttext_classifier.predict(X_test_fasttext)

fasttext_accuracy = accuracy_score(y_test, fasttext_pred)

print("FASTTEXT RESULTS")
print("Accuracy:", fasttext_accuracy)
print(classification_report(y_test, fasttext_pred))

tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)

tfidf_model.fit(X_train_tfidf, y_train)

tfidf_pred = tfidf_model.predict(X_test_tfidf)

tfidf_accuracy = accuracy_score(y_test, tfidf_pred)

print("TF-IDF RESULTS")
print("Accuracy:", tfidf_accuracy)
print(classification_report(y_test, tfidf_pred))

comparison = pd.DataFrame({
    "Technique": ["TF-IDF", "FastText"],
    "Accuracy": [tfidf_accuracy, fasttext_accuracy]
})

print("\nACCURACY COMPARISON")
print(comparison)