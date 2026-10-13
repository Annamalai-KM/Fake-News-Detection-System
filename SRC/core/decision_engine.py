def confidence_based_decision(fake_prob, text_length=0, model_gap=0.0, evidence_strength="NO_EVIDENCE"):
    """
    Dynamic confidence-aware decision engine
    """

    # Base thresholds
    fake_threshold = 0.65
    real_threshold = 0.35

    # 1️⃣ Adjust for text length (long articles → more neutral)
    if text_length > 300:
        fake_threshold += 0.05
        real_threshold -= 0.05

    # 2️⃣ Adjust for model disagreement
    if model_gap < 0.15:  # models disagree
        fake_threshold += 0.05
        real_threshold -= 0.05

    # 3️⃣ Adjust for evidence
    if evidence_strength in ["STRONG_EVIDENCE", "WEAK_EVIDENCE"]:
        fake_threshold += 0.05

    # Final decision
    if fake_prob >= fake_threshold:
        return "🚨 LIKELY FAKE NEWS", "#7a1f1f"

    elif fake_prob <= real_threshold:
        return "✅ LIKELY REAL NEWS", "#1f7a3a"

    else:
        return "⚠️ UNCERTAIN — NEEDS VERIFICATION", "#1f4a7a"
def should_check_evidence(model_gap, ensemble_fake):
    """
    Decide when web evidence is required
    """
    if model_gap > 0.35 or (0.45 <= ensemble_fake <= 0.55):
        return True
    return False
