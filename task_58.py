
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = SVC()

params = {
    "C": [0.1, 1, 10],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale", "auto"]
}

grid = GridSearchCV(
    model, params, cv=5, scoring="accuracy", n_jobs=-1
)

grid.fit(X_train, y_train)

print("Grid Search Best Parameters:", grid.best_params_)

grid_model = grid.best_estimator_
grid_pred = grid_model.predict(X_test)

print("Grid Search Accuracy:", accuracy_score(y_test, grid_pred))



random = RandomizedSearchCV(
    model, params, n_iter=6, cv=5,
    scoring="accuracy", random_state=42, n_jobs=-1
)

random.fit(X_train, y_train)

print("\nRandom Search Best Parameters:", random.best_params_)

random_model = random.best_estimator_
random_pred = random_model.predict(X_test)

print("Random Search Accuracy:", accuracy_score(y_test, random_pred))


print("\nGrid Search Classification Report")
print(classification_report(y_test, grid_pred))

print("\nRandom Search Classification Report")
print(classification_report(y_test, random_pred))
