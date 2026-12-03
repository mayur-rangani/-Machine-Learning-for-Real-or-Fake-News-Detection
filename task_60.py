
import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, RFE, SelectFromModel
from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=3000)

models = {
    "No Feature Selection": "none",

    "Chi-Square": SelectKBest(chi2, k=1000),

    "RFE": RFE(
        LinearSVC(),
        n_features_to_select=1000,
        step=0.2
    ),

    "L1 Feature Selection": SelectFromModel(
        LinearSVC(penalty="l1", dual=False, C=0.1, max_iter=5000),
        max_features=1000,
        threshold=-np.inf
    )
}

results = []

for name, selector in models.items():

    if selector == "none":
        model = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=3000)),
            ("svm", SVC(kernel="linear"))
        ])
    else:
        model = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=3000)),
            ("selection", selector),
            ("svm", SVC(kernel="linear"))
        ])

    start = time.time()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    elapsed_time = time.time() - start

    if selector == "none":
        features = len(model.named_steps["tfidf"].get_feature_names_out())
    else:
        features = model.named_steps["selection"].get_support().sum()

    results.append({
        "Technique": name,
        "Selected Features": features,
        "Accuracy": accuracy,
        "Time (seconds)": round(elapsed_time, 2)
    })

result_df = pd.DataFrame(results)

print("\nFeature Selection Comparison:")
print(result_df)

best = result_df.loc[result_df["Accuracy"].idxmax()]

print("\nBest Feature Selection Technique:")
print(best)