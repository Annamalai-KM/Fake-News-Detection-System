def compute_evidence_score(status):
    if status == "STRONG_EVIDENCE":
        return 0.8
    elif status == "WEAK_EVIDENCE":
        return 0.5
    elif status == "NO_EVIDENCE":
        return 0.2
    else:
        return 0.3

def compute_final_trust(fake_prob, evidence_score):
    trust_score = (1 - fake_prob) * 0.6 + evidence_score * 0.4

    if trust_score >= 0.75:
        return "HIGH TRUST", trust_score
    elif trust_score >= 0.5:
        return "MEDIUM TRUST", trust_score
    else:
        return "LOW TRUST", trust_score