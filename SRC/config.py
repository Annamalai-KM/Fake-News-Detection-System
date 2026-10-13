import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 256

# Confidence thresholds
FAKE_STRONG = 0.85
FAKE_WEAK = 0.65
REAL_WEAK = 0.45
REAL_STRONG = 0.25

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BERT_MODEL_PATH = os.path.join(BASE_DIR, "Models", "distilbert_final")
TFIDF_PATH = os.path.join(BASE_DIR, "Models", "tfidf_vectorizer.pkl")
LR_PATH = os.path.join(BASE_DIR, "Models", "logistic_model.pkl")

API_KEY = os.getenv("GOOGLE_API_KEY")
CX = os.getenv("GOOGLE_CX")

TRUSTED_DOMAINS = [
    "bbc.com", "reuters.com", "thehindu.com",
    "ndtv.com", "cnn.com", "timesofindia.com",
    "gov.in", "who.int", "indiatoday.in"
]