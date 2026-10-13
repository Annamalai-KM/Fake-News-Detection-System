import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ---------------- LOAD DATA ----------------
fake = pd.read_csv("Data/Fake.csv")
true = pd.read_csv("Data/True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

texts = df["text"].astype(str)
labels = df["label"]

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ---------------- TF-IDF ----------------
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ---------------- CLASSIFIER ----------------
clf = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    n_jobs=-1
)

clf.fit(X_train_tfidf, y_train)

# ---------------- EVALUATION ----------------
preds = clf.predict(X_test_tfidf)
print("TF-IDF Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# ---------------- SAVE ----------------
os.makedirs("Models", exist_ok=True)
joblib.dump(tfidf, "Models/tfidf_vectorizer.pkl")
joblib.dump(clf, "Models/logistic_model.pkl")

print("TF-IDF models saved successfully.")