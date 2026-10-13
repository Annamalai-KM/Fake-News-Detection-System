import torch
import joblib
import pandas as pd

from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score

# ===================== CONFIG =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BERT_MODEL_PATH = "Models/distilbert_final"
TFIDF_PATH = "Models/tfidf_vectorizer.pkl"
LR_PATH = "Models/logistic_model.pkl"

DATA_PATH = r"E:\Final_Year_Project\Data\FakeNewsNet.csv"

# ===================== LOAD MODELS =====================
print("Loading models...")

tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_MODEL_PATH)

bert_model = DistilBertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
bert_model.to(DEVICE)
bert_model.eval()

tfidf = joblib.load(TFIDF_PATH)
lr_model = joblib.load(LR_PATH)

print("Models loaded successfully ✅")

# ===================== LOAD DATA =====================
print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH, engine="python", on_bad_lines="skip")

print("Columns found:", df.columns)

# ===== TEXT =====
if "title" in df.columns:
    texts = df["title"].astype(str).tolist()
elif "text" in df.columns:
    texts = df["text"].astype(str).tolist()
else:
    raise Exception("No usable text column found")

# ===== LABEL =====
if "real" in df.columns:
    labels = df["real"].astype(int).tolist()
elif "label" in df.columns:
    labels = df["label"].astype(int).tolist()
else:
    raise Exception("No label column found")

print(f"Dataset size: {len(texts)}")

# ===================== PREDICTION =====================
def predict_bert(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = bert_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    return probs


def predict_tfidf(text):
    vec = tfidf.transform([text])
    return lr_model.predict_proba(vec)[0]


def predict_ensemble(text):
    bert_probs = predict_bert(text)
    tfidf_probs = predict_tfidf(text)

    bert_fake = float(bert_probs[0])
    tfidf_fake = float(tfidf_probs[0])

    gap = abs(bert_fake - tfidf_fake)

    if gap > 0.6:
        ensemble_fake = bert_fake
    elif gap > 0.3:
        ensemble_fake = 0.7 * bert_fake + 0.3 * tfidf_fake
    else:
        ensemble_fake = (bert_fake + tfidf_fake) / 2

    return [ensemble_fake, 1 - ensemble_fake]


# ===================== RUN =====================
print("\nRunning evaluation...")

bert_preds, tfidf_preds, ensemble_preds = [], [], []
bert_probs_all, ensemble_probs_all = [], []

for i, text in enumerate(texts):
    if i % 200 == 0:
        print(f"Processed {i}/{len(texts)}")

    b = predict_bert(text)
    t = predict_tfidf(text)
    e = predict_ensemble(text)

    bert_preds.append(int(b[1] > 0.5))
    tfidf_preds.append(int(t[1] > 0.5))
    ensemble_preds.append(int(e[1] > 0.5))

    bert_probs_all.append(b[1])
    ensemble_probs_all.append(e[1])

print("Evaluation complete ✅")

# ===================== METRICS =====================
def evaluate(name, y_true, y_pred, y_prob=None):
    print(f"\n📊 ===== {name} =====")

    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall   :", round(recall_score(y_true, y_pred), 4))
    print("F1 Score :", round(f1_score(y_true, y_pred), 4))

    if y_prob is not None:
        try:
            print("ROC AUC  :", round(roc_auc_score(y_true, y_prob), 4))
        except:
            pass

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))


# ===================== RESULTS =====================
evaluate("DistilBERT", labels, bert_preds, bert_probs_all)
evaluate("TF-IDF + LR", labels, tfidf_preds)
evaluate("Ensemble", labels, ensemble_preds, ensemble_probs_all)

print("\n🎯 DONE — REAL EVALUATION COMPLETE")