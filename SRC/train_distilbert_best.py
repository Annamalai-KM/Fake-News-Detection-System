import os
os.environ["TRANSFORMERS_NO_TF_IMPORT"] = "1"

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Using device:", device)

# ---------------- CONFIG ----------------
BATCH_SIZE = 8          # Perfect for RTX 3060 (12GB)
MAX_LEN = 256           # Better context for news articles
EPOCHS = 4
LR = 2e-5
MODEL_NAME = "distilbert-base-uncased"
SAVE_PATH = "models/distilbert_final"

# ---------------- LOAD DATA ----------------
df_fake = pd.read_csv("Data/Fake.csv")
df_true = pd.read_csv("Data/True.csv")
df_real = pd.read_csv("Data/real_world_news.csv")

df_fake["label"] = 0   # Fake
df_true["label"] = 1   # Real

# real_world_news.csv must already contain correct labels (0/1)
df = pd.concat([df_fake, df_true, df_real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

texts = df["text"].astype(str).tolist()
labels = df["label"].astype(int).tolist()

X_train, X_val, y_train, y_val = train_test_split(
    texts,
    labels,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# ---------------- TOKENIZER ----------------
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]),
            "labels": torch.tensor(self.labels[idx])
        }

train_dataset = NewsDataset(X_train, y_train, tokenizer)
val_dataset = NewsDataset(X_val, y_val, tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Train steps per epoch:", len(train_loader))

# ---------------- MODEL ----------------
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)
model.to(device)

optimizer = AdamW(model.parameters(), lr=LR)

# ---------------- TRAINING ----------------
best_val_loss = float("inf")
model.train()

for epoch in range(EPOCHS):
    total_train_loss = 0.0

    for batch in train_loader:
        optimizer.zero_grad()

        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    # -------- VALIDATION --------
    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_val_loss += outputs.loss.item()

    avg_val_loss = total_val_loss / len(val_loader)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f}"
    )

    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        os.makedirs(SAVE_PATH, exist_ok=True)
        model.save_pretrained(SAVE_PATH)
        tokenizer.save_pretrained(SAVE_PATH)

    model.train()

print("✅ Training complete.")
print("✅ Best model saved to:", SAVE_PATH)
