"""Run the exported model locally without installing TensorFlow for inference."""
import json
from pathlib import Path
import re
import string

import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "app" / "model.js"


# Both the browser and Streamlit read these expressions from the same file.
RULES_FILE = MODEL_FILE.with_name("rules.js")
RULES = json.loads(RULES_FILE.read_text(encoding="utf-8").strip()
                   .removeprefix("const RULES = ").removesuffix(";"))


def matches(pattern, text):
    return bool(re.search(r"\b(?:" + pattern + r")\b", text))


def maintenance_type(text):
    """Identify physical repairs before asking a four-class model to score them."""
    rules = RULES["maintenance"]
    text = re.sub(r"\b(?:" + rules["location"] + r")\b", "lab", text)

    def hit(key):
        return matches(rules[key], text)

    if hit("devicePart") and not hit("fixtures"):
        return ""
    if hit("obvious") or ((hit("fixtures") or hit("generic")) and hit("fault")):
        return "mixedRepair" if hit("otherIssue") else "facilities"
    return ""


def identify(message):
    """Find clear topics, mixed requests and messages outside the four labels."""
    text = re.sub("[^a-z0-9]+", " ", message.lower()).strip()
    if not text or not re.search("[a-z]", text):
        return "unclear", []
    repair = maintenance_type(text)
    if repair:
        return repair, []
    feedback = matches(RULES["feedback"], text)
    form_issue = matches(RULES["formProblem"], text)
    if feedback and not form_issue and (matches(RULES["offering"], text)
                                        or not matches(RULES["work"], text)):
        return "feedback", []
    if matches(RULES["admin"], text) and not matches("python library|library package|install a library|library error", text):
        return "outside", []
    topics = [key for key, pattern in RULES["topics"].items() if matches(pattern, text)]
    if form_issue and "Technical" not in topics:
        topics.append("Technical")
    # A date enquiry is distinct from a question about grades or deadlines.
    if "Assessment" in topics and matches(RULES["examTime"], text) and not matches(
            "grades?|marks?|scores?|results?|deadline|submissions?|due|answers?|retake|attempts?", text):
        topics.remove("Assessment")
        if "Schedule" not in topics:
            topics.append("Schedule")
    if "Schedule" in topics and ("Assessment" in topics or "Attendance" in topics):
        if not matches("timetables?|schedule|reschedule|time table|venue|what time|class timing|room number", text):
            topics.remove("Schedule")
    if not topics:
        topics = [key for key, pattern in RULES["support"].items() if matches(pattern, text)]
    if not topics:
        return "unclear", []
    return ("mixed" if len(topics) > 1 else ""), topics


class Predictor:
    def __init__(self, path=MODEL_FILE):
        data = path.read_text(encoding="utf-8").strip()
        self.state = json.loads(data.removeprefix("const MODEL = ").removesuffix(";"))
        self.words = {w: i for i, w in enumerate(self.state["words"])}
        self.labels = self.state["labels"]
        if self.state["kind"] == "GRU":
            self.weights = [np.asarray(w) for w in self.state["weights"]]

    def _gru(self, message):
        # Match TextVectorization's ASCII lowercasing and punctuation removal.
        text = message.translate(str.maketrans(string.ascii_uppercase, string.ascii_lowercase,
                                              string.punctuation))
        tokens = text.split()[:self.state["length"]]
        ids = [self.words.get(word, 1) for word in tokens]
        embedding, kernel, recurrent, bias, output, intercept = self.weights
        hidden = np.zeros(recurrent.shape[0])
        # Keras GRU uses reset_after=True and packs the update/reset/candidate gates.
        # Masked padding leaves the state unchanged, so it can be skipped.
        for index in ids:
            xz, xr, xh = np.split(embedding[index] @ kernel + bias[0], 3)
            hz, hr, hh = np.split(hidden @ recurrent + bias[1], 3)
            update = 1 / (1 + np.exp(-xz - hz))
            reset = 1 / (1 + np.exp(-xr - hr))
            candidate = np.tanh(xh + reset * hh)
            hidden = update * hidden + (1 - update) * candidate
        return hidden @ output + intercept, any(i > 1 for i in ids)

    def _linear(self, message):
        # The saved vocabulary already excludes the training stop words.
        vector = np.zeros(len(self.words))
        for token in re.findall(r"[a-z0-9]+", message.lower()):
            if token in self.words:
                vector[self.words[token]] += 1
        known = vector > 0
        vector[known] = 1 + np.log(vector[known])
        vector *= self.state["idf"]
        vector /= np.linalg.norm(vector) or 1
        return np.asarray(self.state["coef"]) @ vector + self.state["intercept"], bool(known.any())

    def analyze(self, message):
        if not message.strip():
            raise ValueError("Please enter a student message first.")
        if not any(ch.isalpha() for ch in message):
            raise ValueError("Please describe the issue in words.")
        reason, topics = identify(message)
        if reason == "facilities":
            return {"category": "Facilities", "probabilities": [], "reason": reason,
                    "route": RULES["maintenance"]["team"], "topics": ["Facilities"]}
        if not topics:
            return {"category": None, "probabilities": [], "reason": reason,
                    "route": "Manual review", "topics": []}
        infer = self._gru if self.state["kind"] == "GRU" else self._linear
        logits, known = infer(message)
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        category = self.labels[scores.argmax()]
        # Keep the actual model probabilities. Policy only decides when to abstain.
        if not reason and len(message.translate(str.maketrans("", "", string.punctuation)).split()) > 40:
            reason = "long"
        if not reason:
            if topics[0] != category:
                reason = "conflict"
            elif not known or scores.max() < self.state["threshold"]:
                reason = "low"
        return {"category": category, "probabilities": scores.tolist(), "known": known,
                "topics": topics, "reason": reason,
                "route": "Manual review" if reason else self.state["teams"][category]}
