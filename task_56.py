
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("dataset/fake_news_dataset.csv")
df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=100)
X = tfidf.fit_transform(X)

model = LogisticRegression(max_iter=1000)

rfe = RFE(model, n_features_to_select=20)
rfe.fit(X, y)

features = tfidf.get_feature_names_out()

selected = features[rfe.support_]

print("Selected Important Features:")
print(selected)

ranking = pd.DataFrame({
    "Feature": features,
    "Ranking": rfe.ranking_
})

print("\nFeature Ranking:")
print(ranking.sort_values("Ranking"))
