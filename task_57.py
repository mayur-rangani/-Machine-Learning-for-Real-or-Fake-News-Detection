
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("dataset/fake_news_dataset.csv")
df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=1000)

X = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred1 = model.predict(X_test)

print("Before LASSO")
print("Accuracy:", accuracy_score(y_test, pred1))
print("F1 Score:", f1_score(y_test, pred1, average="weighted"))

lasso = LogisticRegression(
    penalty="l1", solver="liblinear", C=0.5, max_iter=1000
)

lasso.fit(X_train, y_train)

selected = lasso.coef_[0] != 0

X_train_new = X_train[:, selected]
X_test_new = X_test[:, selected]

model2 = LogisticRegression(max_iter=1000)
model2.fit(X_train_new, y_train)

pred2 = model2.predict(X_test_new)

print("\nAfter LASSO")
print("Selected Features:", selected.sum())
print("Accuracy:", accuracy_score(y_test, pred2))
print("F1 Score:", f1_score(y_test, pred2, average="weighted"))

words = tfidf.get_feature_names_out()
print("\nImportant Words:")
print(words[selected])
