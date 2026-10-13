from sklearn.feature_extraction.text import TfidfVectorizer

def extract_keywords(text, top_n=10):
    """
    Extract top keywords using TF-IDF (lightweight & stable)
    """
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=top_n
        )
        tfidf = vectorizer.fit_transform([text])
        return vectorizer.get_feature_names_out().tolist()
    except Exception:
        return []