
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score

from skopt import BayesSearchCV
from skopt.space import Real, Categorical

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000)),
    ("svm", SVC())
])

params = {
    "svm__C": [0.1, 1, 10],
    "svm__kernel": ["linear", "rbf"],
    "svm__gamma": ["scale", "auto"]
}

start = time.time()

grid = GridSearchCV(model, params, cv=3, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

grid_time = time.time() - start
grid_accuracy = accuracy_score(y_test, grid.predict(X_test))

start = time.time()

random = RandomizedSearchCV(
    model, params, n_iter=6, cv=3,
    scoring="accuracy", random_state=42, n_jobs=-1
)

random.fit(X_train, y_train)

random_time = time.time() - start
random_accuracy = accuracy_score(y_test, random.predict(X_test))

start = time.time()

bayes = BayesSearchCV(
    model,
    {
        "svm__C": Real(0.01, 100, prior="log-uniform"),
        "svm__kernel": Categorical(["linear", "rbf"]),
        "svm__gamma": Categorical(["scale", "auto"])
    },
    n_iter=10,
    cv=3,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)

bayes.fit(X_train, y_train)

bayes_time = time.time() - start
bayes_accuracy = accuracy_score(y_test, bayes.predict(X_test))

results = pd.DataFrame({
    "Method": ["Grid Search", "Random Search", "Bayesian Optimization"],
    "Accuracy": [grid_accuracy, random_accuracy, bayes_accuracy],
    "Time (seconds)": [grid_time, random_time, bayes_time]
})

print("\nOptimization Results:")
print(results)

print("\nBest Bayesian Parameters:")
print(bayes.best_params_)

print("\nBest Bayesian CV Accuracy:")
print(bayes.best_score_)