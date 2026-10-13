import joblib
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from config import DEVICE, BERT_MODEL_PATH, TFIDF_PATH, LR_PATH

def load_models():
    tokenizer = DistilBertTokenizerFast.from_pretrained(BERT_MODEL_PATH)
    bert_model = DistilBertForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
    bert_model.to(DEVICE)
    bert_model.eval()

    tfidf = joblib.load(TFIDF_PATH)
    lr_model = joblib.load(LR_PATH)

    return tokenizer, bert_model, tfidf, lr_model