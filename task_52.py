
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



count = CountVectorizer()

X_train_count = count.fit_transform(X_train)
X_test_count = count.transform(X_test)

model1 = MultinomialNB()
model1.fit(X_train_count, y_train)

pred1 = model1.predict(X_test_count)

accuracy1 = accuracy_score(y_test, pred1)

print("Raw Text Accuracy:", accuracy1)



tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model2 = MultinomialNB()
model2.fit(X_train_tfidf, y_train)

pred2 = model2.predict(X_test_tfidf)

accuracy2 = accuracy_score(y_test, pred2)

print("TF-IDF Accuracy:", accuracy2)

print("\nPerformance Comparison")

print("Raw Text:", accuracy1 * 100, "%")
print("TF-IDF:", accuracy2 * 100, "%")

print("\nTF-IDF Classification Report")
print(classification_report(y_test, pred2))
