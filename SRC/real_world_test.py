import os
os.environ["TRANSFORMERS_NO_TF_IMPORT"] = "1"

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "models/distilbert_final"

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# ---------------- LOAD REAL-WORLD DATA ----------------
df = pd.read_csv("Data/real_world_news.csv")

texts = df["text"].astype(str).tolist()
labels = df["label"].astype(int).tolist()  # 0 = Fake, 1 = Real

print("Real-world samples:", len(texts))

# ---------------- TOKENIZE ----------------
enc = tokenizer(
    texts,
    truncation=True,
    padding=True,
    max_length=256
)

enc = {
    "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
    "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
}

# ---------------- DATASET ----------------
class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }

    def __len__(self):
        return len(self.labels)

dataset = NewsDataset(enc, labels)
loader = DataLoader(dataset, batch_size=8, shuffle=False)

# ---------------- EVALUATE ----------------
preds = []
true_labels = []

with torch.no_grad():
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(outputs.logits, dim=1)

        preds.extend(predictions.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

# ---------------- RESULTS ----------------
print("\nAccuracy:", accuracy_score(true_labels, preds))
print("\nClassification Report:")
print(classification_report(true_labels, preds, target_names=["Fake", "Real"]))