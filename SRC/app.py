import streamlit as st
import torch
import joblib
import numpy as np
import re
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from dotenv import load_dotenv
load_dotenv()

import os

# ===================== CONFIG =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BERT_MODEL_PATH = "Models/distilbert_final"
TFIDF_PATH = "Models/tfidf_vectorizer.pkl"
LR_PATH = "Models/logistic_model.pkl"

# ===================== PAGE ======================
st.set_page_config(
    page_title="Fake News Detection System",
    layout="centered"
)

# ===================== LOAD MODELS =================
@st.cache_resource
def load_models():
    tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_MODEL_PATH)
    bert_model = DistilBertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
    bert_model.to(DEVICE)
    bert_model.eval()

    tfidf = joblib.load(TFIDF_PATH)
    lr_model = joblib.load(LR_PATH)

    return tokenizer, bert_model, tfidf, lr_model


tokenizer, bert_model, tfidf, lr_model = load_models()

# ===================== HEADER =====================
st.markdown("## 📰 Fake News Detection System")
st.caption(
    "Deployable & Explainable Real-Time Fake News Detection System "
    "using Machine Learning, DistilBERT, Ensemble Logic, and Evidence Awareness."
)

# ===================== INPUT ======================
news_text = st.text_area(
    "Paste the full news article below:",
    height=220,
    placeholder="Paste the complete news article here..."
)

# ===================== HELPER FUNCTIONS =====================
def extract_keywords(text, top_k=8):
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    return sorted(freq, key=freq.get, reverse=True)[:top_k]


def evidence_heuristic(text):
    trusted_terms = [
        "reuters", "bbc", "ndtv", "the hindu", "times of india",
        "associated press", "government", "official", "statement"
    ]
    score = sum(1 for t in trusted_terms if t in text.lower())

    if score >= 2:
        return "WEAK_EVIDENCE", "Medium Trust"
    else:
        return "NO_EVIDENCE", "Low Trust"

def build_search_query(text):
    text = re.sub(r'\b\d+\s*(minute|minutes|hour|hours|day|days)\s*ago\b', '', text, flags=re.IGNORECASE)

    words = re.findall(r'\b[A-Za-z]{5,}\b', text)

    stopwords = {"after", "about", "their", "there", "which", "would", "could", "should", "because", "during"}

    keywords = [w for w in words if w.lower() not in stopwords]

    return " ".join(keywords[:6])
    
#Google Fact-Check API integration

import requests
import os

def google_fact_check(query):
    api_key = os.getenv("GOOGLE_API_KEY")
    cx = os.getenv("GOOGLE_CX")

    if not api_key or not cx:
        return "API_NOT_CONFIGURED", []

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": api_key,
        "cx": cx,
        "q": query,
        "num": 10
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        links = []
        if "items" in data:
            for item in data["items"]:
                links.append(item["link"])

        return "SUCCESS", links

    except Exception as e:
        return "ERROR", []

TRUSTED_DOMAINS = [
    "ndtv.com",
    "bbc.com",
    "reuters.com",
    "thehindu.com",
    "cnn.com",
    "timesofindia.com",
    "who.int",
    "gov.in",
    "theverge.com",
    "techcrunch.com",
    "bloomberg.com",
    "forbes.com"
]

# ===================== DETECTION =====================
if st.button("🔍 Detect") and news_text.strip():

    # -------- DistilBERT --------
    inputs = tokenizer(
        news_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = bert_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    bert_fake = round(min(float(probs[0]), 0.95), 2)
    bert_real = round(min(float(probs[1]), 0.95), 2)

    # -------- TF-IDF + LR --------
    tfidf_vec = tfidf.transform([news_text])
    lr_probs = lr_model.predict_proba(tfidf_vec)[0]

    tfidf_fake, tfidf_real = float(lr_probs[0]), float(lr_probs[1])

  # -------- Smart Adaptive Ensemble --------
    model_gap = abs(bert_fake - tfidf_fake)

    if model_gap > 0.6:
    # Huge disagreement → trust BERT fully
     ensemble_fake = round(bert_fake, 2)

    elif model_gap > 0.3:
     # Moderate disagreement → weighted average (BERT dominant)
     ensemble_fake = round(0.7 * bert_fake + 0.3 * tfidf_fake, 2)

    else:
    # Small disagreement → equal average
     ensemble_fake = round((bert_fake + tfidf_fake) / 2, 2)

    ensemble_real = round(1 - ensemble_fake, 2)

    # -------- Disagreement --------
    model_gap = round(abs(bert_fake - tfidf_fake), 2)

    # -------- Improved Uncertainty Logic --------
    if model_gap > 0.6:
     # Large disagreement but ensemble strongly confident
     forced_uncertain = 0.45 <= ensemble_fake <= 0.55
    else:
     forced_uncertain = (0.45 <= ensemble_fake <= 0.55)

    def is_relevant(link, keywords):
     link = link.lower()

    # Keep only important keywords (remove stopwords)
     important_keywords = [k for k in keywords if len(k) > 4]

     match_count = sum(1 for word in important_keywords if word in link)

     return match_count >= 1   # relaxed condition

# -------- GOOGLE VERIFICATION --------

    clean_text = re.sub(r'[^\w\s]', '', news_text)
    words = clean_text.split()

# STEP 1 → Extract entities (IMPORTANT)
    entities = [w for w in words if w.istitle()]

# STEP 2 → Keep important keywords
    keywords = [w for w in words if len(w) > 4]

# STEP 3 → BUILD SMART QUERY
     # Extract headline from input
    lines = news_text.strip().split("\n")
    lines = [l for l in lines if l.strip() != ""]
    headline = lines[0]
    keywords = headline.lower().split()
    query = f"{headline} site:ndtv.com OR site:bbc.com OR site:reuters.com OR site:timesofindia.com"
    status, links = google_fact_check(query)

# Fallback if no results
    if not links:
     simple_query = " ".join(words[:6])
     status, links = google_fact_check(simple_query)

# STEP 3 → DEBUG
    st.write("Query:", query)
    st.write("Links:", links)

    from urllib.parse import urlparse

    trusted_hits = 0
    relevant_links = []
    
    # Extract headline from input
    lines = news_text.strip().split("\n")
    lines = [l for l in lines if l.strip() != ""]
    keywords = headline.lower().split()

    for link in links:
     domain = urlparse(link).netloc.lower().replace("www.", "")

     for trusted in TRUSTED_DOMAINS:
        if domain.endswith(trusted) and is_relevant(link, keywords):
            trusted_hits += 1
            relevant_links.append(link)
            break

# Score adjustment
    if trusted_hits >= 1:
     ensemble_fake = round(max(ensemble_fake - 0.4, 0), 2)
    else:
     ensemble_fake = round(min(ensemble_fake + 0.05, 1), 2)

    # -------- Decision --------
    if forced_uncertain:
     decision = "⚠️ UNCERTAIN — MODEL DISAGREEMENT"

    elif trusted_hits >= 1:
     decision = "🟢 REAL NEWS (Verified by sources)"

    elif ensemble_fake > 0.6:
     decision = "🚨 LIKELY FAKE NEWS"

    else:
     decision = "✅ LIKELY REAL NEWS"

    # -------- Color Mapping --------
    if "UNCERTAIN" in decision:
     color = "#f1c40f"   # yellow

    elif "REAL NEWS" in decision:
     color = "#27ae60"   # green

    elif "FAKE NEWS" in decision:
     color = "#e74c3c"   # red

    else:
     color = "#3498db"   # blue (fallback)

    # ===================== RESULT =====================
    st.markdown(
        f"""
        <div style="background:{color};
                    padding:14px;
                    border-radius:8px;
                    color:white;
                    font-weight:600;
                    text-align:center">
            {decision}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ===================== CONFIDENCE =================
    st.markdown("### 🔍 Model Confidence")
    st.write(f"**DistilBERT** → Fake: `{bert_fake:.2f}` | Real: `{bert_real:.2f}`")
    st.write(f"**TF-IDF + LR** → Fake: `{tfidf_fake:.2f}` | Real: `{tfidf_real:.2f}`")
    st.write(f"**Ensemble** → Fake: `{ensemble_fake:.2f}` | Real: `{ensemble_real:.2f}`")
    st.write(f"**Model Disagreement Gap** → `{model_gap:.2f}`")

    # ===================== EXPLANATION =================
    st.markdown("### 🧠 Explanation")
    st.write("**Dominant Model:** DistilBERT (context-aware)")
    st.write("**Top Keywords:**", ", ".join(extract_keywords(news_text)))
    st.write("**Linguistic Patterns:** Neutral / Narrative-based content")

    # ===================== EVIDENCE =====================
    st.markdown("### 🌐 Google Verification Results")
    st.write("Search Status:", status)
    st.write("Trusted Sources Found:", trusted_hits)

    if links:
     st.write("Top Links:")
     for link in relevant_links[:5]:
        st.write(link)

    # ===================== DISCLAIMER =================
    st.caption(
        "⚠️ This system provides decision support only. "
        "Predictions are based on linguistic patterns, model agreement, "
        "and limited evidence cues. Final human verification is recommended."
    )
import os