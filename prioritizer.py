from config import (
    LABEL_PRIORITY_BASE,
    LOW_CONFIDENCE_FLOOR,
    PRIORITY_BUCKETS,
    PRIORITY_WEIGHTS,
)


def score(features):
    if features.get("is_spam"):
        return 0.0

    label = features.get("label", "other")
    confidence = features.get("confidence", 0.0)
    severity = features.get("severity", 0.0)
    severity_hit = 1.0 if features.get("severity_hit") else 0.0
    comments = features.get("comments", 0)
    reactions = features.get("reactions", 0)
    body_length = features.get("body_length", 0)

    # Damp label weight when classifier unsure.
    label_score = LABEL_PRIORITY_BASE.get(label, 0.2)
    if confidence < LOW_CONFIDENCE_FLOOR:
        label_score *= 0.5

    # Negative tone only matters much for bugs.
    sent_score = severity if label == "bug" else severity * 0.3

    comments_score = min(comments / 10.0, 1.0)
    reactions_score = min(reactions / 5.0, 1.0)
    length_score = min(body_length / 500.0, 1.0)

    w = PRIORITY_WEIGHTS
    total = (
        w["label"] * label_score
        + w["sentiment"] * sent_score
        + w["severity_hit"] * severity_hit
        + w["comments"] * comments_score
        + w["reactions"] * reactions_score
        + w["confidence"] * confidence
        + w["length"] * length_score
    )
    return round(min(total, 1.0), 4)


def bucket(s):
    for threshold, name in PRIORITY_BUCKETS:
        if s >= threshold:
            return name
    return "low"
