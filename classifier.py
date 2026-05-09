import csv
import re

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    CLASSIFIER_PATH,
    KEYWORD_RULES,
    MODELS_DIR,
    STRONG_RULE_OVERRIDE,
    TRAINING_CSV,
    WEAK_RULE_OVERRIDE,
)

_RULES = {
    lbl: {
        "strong": re.compile(rules["strong"], re.IGNORECASE),
        "weak": re.compile(rules["weak"], re.IGNORECASE),
    }
    for lbl, rules in KEYWORD_RULES.items()
}


def _read_csv(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def _build_pipeline():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=2.0,
                ),
            ),
        ]
    )


def train(csv_path=TRAINING_CSV, save=True):
    texts, labels = _read_csv(csv_path)
    pipe = _build_pipeline()
    pipe.fit(texts, labels)
    if save:
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(pipe, CLASSIFIER_PATH)
    return pipe


def evaluate(csv_path=TRAINING_CSV, test_size=0.2, seed=42):
    texts, labels = _read_csv(csv_path)
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    pipe = _build_pipeline()
    pipe.fit(x_tr, y_tr)
    pred = pipe.predict(x_te)
    return classification_report(y_te, pred, zero_division=0)


def load_or_train():
    if CLASSIFIER_PATH.exists():
        return joblib.load(CLASSIFIER_PATH)
    return train()


_PRIORITY = ["bug", "feature", "question", "other"]


def _rule_signals(title, full_text):
    return {
        lbl: {
            "strong": bool(rx["strong"].search(title)),
            "weak": bool(rx["weak"].search(full_text)),
        }
        for lbl, rx in _RULES.items()
    }


def _pick_rule_label(signals):
    strong = [l for l in _PRIORITY if signals[l]["strong"]]
    if strong:
        return strong[0], "strong"
    weak = [l for l in _PRIORITY if signals[l]["weak"]]
    if len(weak) == 1:
        return weak[0], "weak"
    return None, None


def classify(title, full_text, model):
    classes = list(model.classes_)
    proba = model.predict_proba([full_text])[0]
    scores = dict(zip(classes, [float(p) for p in proba]))

    model_label = max(scores, key=scores.get)
    model_conf = scores[model_label]

    signals = _rule_signals(title, full_text)
    rule_label, rule_strength = _pick_rule_label(signals)

    final_label = model_label
    override_reason = None

    if rule_label and rule_label in scores:
        threshold = (
            STRONG_RULE_OVERRIDE if rule_strength == "strong" else WEAK_RULE_OVERRIDE
        )
        if model_conf < threshold and rule_label != model_label:
            final_label = rule_label
            override_reason = f"{rule_strength}_rule"
        elif rule_label == model_label:
            override_reason = f"{rule_strength}_rule_agrees"

    return {
        "label": final_label,
        "confidence": float(scores[final_label]),
        "model_label": model_label,
        "model_confidence": float(model_conf),
        "scores": scores,
        "rule_label": rule_label,
        "rule_strength": rule_strength,
        "override_reason": override_reason,
        "rule_hits": [l for l, s in signals.items() if s["strong"] or s["weak"]],
    }
