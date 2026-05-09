from collections import Counter

_INTERESTING_ENT_TYPES = {"PRODUCT", "ORG", "LANGUAGE", "WORK_OF_ART", "GPE", "EVENT"}


def extract_tags(text, nlp, top_n=5):
    if not text.strip():
        return []
    doc = nlp(text)

    seen = set()
    tags = []

    def push(t):
        if t and t not in seen:
            seen.add(t)
            tags.append(t)

    for ent in doc.ents:
        if ent.label_ in _INTERESTING_ENT_TYPES:
            push(ent.text.strip().lower())

    chunks = Counter()
    for chunk in doc.noun_chunks:
        cleaned = " ".join(t.lemma_.lower() for t in chunk if not t.is_stop and t.is_alpha)
        if 1 <= len(cleaned.split()) <= 3 and len(cleaned) > 2:
            chunks[cleaned] += 1

    for word, _ in chunks.most_common(top_n * 2):
        push(word)

    return tags[:top_n]
