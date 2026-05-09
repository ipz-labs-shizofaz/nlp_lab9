import re

import spacy

from config import SPACY_MODEL, SPAM_MIN_LENGTH, SPAM_PATTERNS

_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]+`")
_HTML = re.compile(r"<(?!spam)[^>]+>", re.IGNORECASE)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"https?://\S+")
_QUOTE = re.compile(r"^>.*$", re.MULTILINE)
_WS = re.compile(r"[ \t]+")
_SPAM = [re.compile(p, re.IGNORECASE) for p in SPAM_PATTERNS]


def load_nlp():
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        from spacy.cli import download
        download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


def strip_markdown(text):
    text = _CODE_FENCE.sub(" ", text or "")
    text = _INLINE_CODE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = _QUOTE.sub(" ", text)
    return _WS.sub(" ", text).strip()


def is_spam(title, body):
    title = (title or "").strip()
    body = (body or "").strip()
    if any(rx.search(title) for rx in _SPAM):
        return True
    return len(title) < SPAM_MIN_LENGTH and len(body) < 30


def prepare(issue):
    title = issue["title"] or ""
    body = strip_markdown(issue["body"])[:2000]

    # Repeat title so short titles don't get drowned by long bodies.
    clf_text = f"{title}. {title}. {title}. {body}".strip()
    cleaned = f"{title}. {body}".strip()

    return {
        "title": title,
        "body": body,
        "clf_text": clf_text,
        "cleaned": cleaned,
        "is_spam": is_spam(title, body),
    }
