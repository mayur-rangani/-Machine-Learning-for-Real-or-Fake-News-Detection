
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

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

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

xgb_pred = xgb.predict(X_test)

print("\n----- XGBoost Results -----")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print(classification_report(y_test, xgb_pred))

lgbm = LGBMClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    num_leaves=15,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

lgbm.fit(X_train, y_train)

lgbm_pred = lgbm.predict(X_test)

print("\nLightGBM Results")
print("Accuracy:", accuracy_score(y_test, lgbm_pred))
print(classification_report(y_test, lgbm_pred))

print("\nModel Comparison")
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
print("LightGBM Accuracy:", accuracy_score(y_test, lgbm_pred))
