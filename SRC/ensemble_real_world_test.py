import torch
import pandas as pd
import joblib
import numpy as np

from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BERT_MODEL_PATH = "Models/distilbert_domain_adapted"
TFIDF_PATH = "Models/tfidf_vectorizer.pkl"
LR_PATH = "Models/logistic_model.pkl"

DATA_PATH = "Data/real_world_news.csv"

# Ensemble weights (tuned for robustness)
BERT_WEIGHT = 0.6
TFIDF_WEIGHT = 0.4
THRESHOLD = 0.5

print(f"Using device: {DEVICE}")

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)

texts = df["text"].astype(str).tolist()
true_labels = df["label"].astype(int).tolist()

print(f"Samples: {len(texts)}")

# ---------------- LOAD TF-IDF MODEL ----------------
tfidf = joblib.load(TFIDF_PATH)
lr_model = joblib.load(LR_PATH)

tfidf_features = tfidf.transform(texts)
tfidf_probs = lr_model.predict_proba(tfidf_features)[:, 1]  # REAL prob

# ---------------- LOAD DISTILBERT ----------------
tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
model.to(DEVICE)
model.eval()

enc = tokenizer(
    texts,
    truncation=True,
    padding=True,
    max_length=192,
    return_tensors="pt"
)

bert_probs = []

with torch.no_grad():
    for i in range(len(texts)):
        input_ids = enc["input_ids"][i].unsqueeze(0).to(DEVICE)
        attention_mask = enc["attention_mask"][i].unsqueeze(0).to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probs = torch.softmax(outputs.logits, dim=1)
        bert_probs.append(probs[0, 1].item())  # REAL prob

bert_probs = np.array(bert_probs)

# ---------------- ENSEMBLE (SOFT VOTING) ----------------
final_preds = []

for b_prob, t_prob in zip(bert_probs, tfidf_probs):
    final_score = BERT_WEIGHT * b_prob + TFIDF_WEIGHT * t_prob
    final_preds.append(1 if final_score >= THRESHOLD else 0)

# ---------------- RESULTS ----------------
print("\nENSEMBLE RESULTS")
print("Accuracy:", accuracy_score(true_labels, final_preds))
print(classification_report(
    true_labels,
    final_preds,
    target_names=["Fake", "Real"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(true_labels, final_preds))