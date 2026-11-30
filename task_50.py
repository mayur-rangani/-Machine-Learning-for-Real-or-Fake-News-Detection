
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import gensim.downloader as api

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"].astype(str)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

count = CountVectorizer(max_features=5000)

X_train_count = count.fit_transform(X_train)
X_test_count = count.transform(X_test)

count_model = LogisticRegression(max_iter=1000)
count_model.fit(X_train_count, y_train)

count_pred = count_model.predict(X_test_count)

count_accuracy = accuracy_score(y_test, count_pred)


tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)
tfidf_model.fit(X_train_tfidf, y_train)

tfidf_pred = tfidf_model.predict(X_test_tfidf)

tfidf_accuracy = accuracy_score(y_test, tfidf_pred)

glove_vectors = api.load("glove-wiki-gigaword-100")

print("GloVe embeddings loaded successfully!")


X_train_glove = []
X_test_glove = []

for article in X_train:

    words = article.lower().split()
    vectors = []

    for word in words:
        if word in glove_vectors:
            vectors.append(glove_vectors[word])

    if len(vectors) > 0:
        article_vector = np.mean(vectors, axis=0)
    else:
        article_vector = np.zeros(100)

    X_train_glove.append(article_vector)


for article in X_test:

    words = article.lower().split()
    vectors = []

    for word in words:
        if word in glove_vectors:
            vectors.append(glove_vectors[word])

    if len(vectors) > 0:
        article_vector = np.mean(vectors, axis=0)
    else:
        article_vector = np.zeros(100)

    X_test_glove.append(article_vector)


X_train_glove = np.array(X_train_glove)
X_test_glove = np.array(X_test_glove)


glove_model = LogisticRegression(max_iter=1000)

glove_model.fit(X_train_glove, y_train)

glove_pred = glove_model.predict(X_test_glove)

glove_accuracy = accuracy_score(y_test, glove_pred)


comparison = pd.DataFrame({
    "Technique": ["Count Vectorizer", "TF-IDF", "GloVe"],
    "Accuracy": [
        count_accuracy,
        tfidf_accuracy,
        glove_accuracy
    ]
})

print("VECTORISATION TECHNIQUE COMPARISON")
print(comparison)

print("\nGLOVE CLASSIFICATION REPORT")
print(classification_report(y_test, glove_pred))
