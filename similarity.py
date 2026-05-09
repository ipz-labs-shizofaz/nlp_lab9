from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config import EMBEDDING_MODEL


def load_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts, model):
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def find_duplicates(embeddings, threshold=0.78):
    n = len(embeddings)
    if n < 2:
        return []

    sim = cosine_similarity(embeddings)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, set()).add(i)

    return [g for g in groups.values() if len(g) > 1]


def assign_group_ids(n, groups):
    out = [None] * n
    for gid, members in enumerate(groups):
        for m in members:
            out[m] = gid
    return out
