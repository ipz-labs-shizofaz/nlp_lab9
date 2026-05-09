import re

from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import SEVERITY_KEYWORDS

_analyzer = SentimentIntensityAnalyzer()
_severity_rx = re.compile(SEVERITY_KEYWORDS, re.IGNORECASE)


def analyze(text):
    text = text or ""
    compound = _analyzer.polarity_scores(text)["compound"]
    polarity = TextBlob(text).sentiment.polarity

    avg = (compound + polarity) / 2
    if avg <= -0.2:
        label = "negative"
    elif avg >= 0.2:
        label = "positive"
    else:
        label = "neutral"

    severity_hit = bool(_severity_rx.search(text))
    severity = min(max(-compound, 0.0) + (0.6 if severity_hit else 0.0), 1.0)

    return {
        "vader_compound": compound,
        "textblob_polarity": polarity,
        "label": label,
        "severity": severity,
        "severity_hit": severity_hit,
    }
