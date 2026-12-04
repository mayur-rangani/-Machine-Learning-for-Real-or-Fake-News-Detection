
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

df["label"] = df["label"].str.lower().map({
    "fake": 0,
    "real": 1
})

df = df.dropna(subset=["label"])

X = df["text"]
y = df["label"].astype(int)

tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = [
    ("NB", MultinomialNB()),
    ("SVM", LinearSVC()),
    ("RF", RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    ))
]

meta_model = LogisticRegression(max_iter=1000)

stacking = StackingClassifier(
    estimators=models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

stacking.fit(X_train, y_train)

y_pred = stacking.predict(X_test)

print("Stacking Model Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
