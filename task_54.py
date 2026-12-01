
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset/fake_news_dataset.csv")

df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)



dt = DecisionTreeClassifier(
    max_depth=20,
    random_state=42
)

dt.fit(X_train_tfidf, y_train)

dt_pred = dt.predict(X_test_tfidf)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("Decision Tree Accuracy:", dt_accuracy)



rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_tfidf, y_train)

rf_pred = rf.predict(X_test_tfidf)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:", rf_accuracy)



print("\nModel Comparison")

print("Decision Tree:", dt_accuracy * 100, "%")
print("Random Forest:", rf_accuracy * 100, "%")



print("\nDecision Tree Report")
print(classification_report(y_test, dt_pred))

print("\nRandom Forest Report")
print(classification_report(y_test, rf_pred))



features = tfidf.get_feature_names_out()

dt_importance = pd.DataFrame({
    "Word": features,
    "Importance": dt.feature_importances_
})

rf_importance = pd.DataFrame({
    "Word": features,
    "Importance": rf.feature_importances_
})

print("\nDecision Tree Important Features")
print(dt_importance.sort_values(
    by="Importance", ascending=False
).head(10))

print("\nRandom Forest Important Features")
print(rf_importance.sort_values(
    by="Importance", ascending=False
).head(10))
