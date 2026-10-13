import re

def detect_linguistic_patterns(text):
    """
    Detect common linguistic patterns associated with misleading or fake news.
    Returns a list of detected patterns.
    """

    patterns = []

    text_lower = text.lower()

    sensational_words = [
        "shocking", "breaking", "exclusive", "unbelievable",
        "you won’t believe", "must see", "huge reveal"
    ]

    absolute_claims = [
        "always", "never", "guaranteed", "100%", "no doubt"
    ]

    emotional_triggers = [
        "outrage", "anger", "fear", "panic", "threat",
        "crisis", "disaster"
    ]

    for word in sensational_words:
        if word in text_lower:
            patterns.append("Sensational language")

    for word in absolute_claims:
        if re.search(rf"\b{word}\b", text_lower):
            patterns.append("Absolute or overconfident claim")

    for word in emotional_triggers:
        if word in text_lower:
            patterns.append("Emotionally charged wording")

    if text.count("!") >= 3:
        patterns.append("Excessive punctuation")

    return list(set(patterns))  # remove duplicates