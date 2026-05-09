from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
TRAINING_CSV = DATA_DIR / "training_issues.csv"
CLASSIFIER_PATH = MODELS_DIR / "clf.joblib"
REPORT_JSON = OUTPUT_DIR / "report.json"

LABELS = ["bug", "feature", "question", "other"]

SPACY_MODEL = "en_core_web_sm"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DUPLICATE_THRESHOLD = 0.78

KEYWORD_RULES = {
    "bug": {
        "strong": (
            r"\b(crash(es|ed|ing)?|traceback|regression|stack ?trace|stops? working|"
            r"no longer works?|broken|throws? .{0,20}(error|exception)|"
            r"memory leaks?|race condition|panic|segfault)\b|"
            r"\b(40[0-9]|50[0-9])\b\s*(error|status)?|"
            r"\b(doesn'?t|does\s+not|don'?t|do\s+not|didn'?t|did\s+not|"
            r"isn'?t|aren'?t|wasn'?t|weren'?t|shouldn'?t|should\s+not)\s+\w+|"
            r"\b[A-Z][a-zA-Z]*(Error|Exception)\b|\b(ENOENT|EACCES|EPERM|EBUSY|ETIMEDOUT)\b|"
            r"\bnot\s+\w+(ed|ing)\b|"
            r"\bnot\s+(work|load|open|start|render|trigger|fire|update|"
            r"display|hide|show|discard|reflect|expand|collapse)\s+correctly\b|"
            r"\bunresponsiveness?\b|\bhangs?\b|\bfreezes?\b|\bstuck\b|"
            r"\b(can'?t|cannot|couldn'?t|could\s+not|unable\s+to)\s+\w+|"
            r"\b(after|since)\s+(update|upgrade|upgrading|updating|installing|"
            r"version|restart|reconnect|reload|reboot)\b|"
            r"\bis\s+(incorrect(ly)?|wrong(ly)?|broken|missing|empty|useless|"
            r"alarming(ly)?|stupid|inconsistent)\b|"
            r"\b(spurious|misposition(ed)?|misaligned|mismatched|garbled|useless)\b|"
            r"\btake(s|n)?\s+(a\s+)?(very\s+)?long\s+time\b"
        ),
        "weak": (
            r"\b(error|exception|fail(s|ed|ing)?|bug|leaks?|"
            r"unexpected|incorrect(ly)?|wrong(ly)?|missing|undefined|"
            r"weird|raises?|broken|stale|alarmingly)\b"
        ),
    },
    "feature": {
        "strong": (
            r"^(add|support|implement|allow|enable|introduce|provide|expose|"
            r"improve|enhance|extend)\b|"
            r"\b(feature request|please add|would be (nice|great|good)|"
            r"would (like|love) to|enhancement request|propose|proposal:?|"
            r"should (also |be able to |have |support ))\b"
        ),
        "weak": (
            r"\b(feature|enhancement|new|api|integration|webhook|plugin)\b|"
            r"^(could|can we) (we |you )?(add|support|have)"
        ),
    },
    "question": {
        "strong": (
            r"^(how|why|when|where|is it possible|"
            r"can (i|someone|you|we|anyone)|could (i|someone|you|we|anyone)|"
            r"what (is|are|does|happens)|what's|does anyone|are there)\b|"
            r"\?\s*$"
        ),
        "weak": (
            r"\b(help|guide|documentation|docs|tutorial|example|"
            r"is there a way|recommend(ed)?)\b"
        ),
    },
    "other": {
        "strong": (
            r"^(docs?:|doc:|chore:|ci:|test:|refactor:|build:|release:)|"
            r"^\[(docs?|doc|chore|ci|tests?|refactor|build|release|meta)\]|"
            r"\b(changelog|typo|cleanup|deprecate|deprecated|"
            r"contribution guidelines|move (ci|to)|rfc:|meta:|tracking issue)\b"
        ),
        "weak": r"\b(internal|migrate|sync|reorganize|update readme|license header)\b",
    },
}

STRONG_RULE_OVERRIDE = 0.65
WEAK_RULE_OVERRIDE = 0.50

SEVERITY_KEYWORDS = (
    r"\b(critical|urgent|blocker|p0|p1|production|data loss|security|"
    r"vulnerability|cve|exploit|breach|cannot|crashes? on startup|"
    r"corruption|deadlock)\b|\[security\]|\[bug\]|\[critical\]"
)

SPAM_PATTERNS = (
    r"^<\s*spam\s*>$",
    r"^\s*\.\s*$",
    r"^(test|asdf|qwerty|hi|hello)\s*$",
    r"\bllm junk\b",
)
SPAM_MIN_LENGTH = 12

PRIORITY_WEIGHTS = {
    "label": 0.30,
    "sentiment": 0.10,
    "severity_hit": 0.20,
    "comments": 0.15,
    "reactions": 0.10,
    "confidence": 0.05,
    "length": 0.10,
}

LABEL_PRIORITY_BASE = {"bug": 1.0, "feature": 0.5, "question": 0.3, "other": 0.2}

LOW_CONFIDENCE_FLOOR = 0.25

PRIORITY_BUCKETS = [
    (0.70, "critical"),
    (0.50, "high"),
    (0.30, "medium"),
    (0.0, "low"),
]
