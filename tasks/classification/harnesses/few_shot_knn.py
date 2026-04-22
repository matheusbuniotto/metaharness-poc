"""Few-shot harness with Jaccard similarity-based example selection (BM25-like)."""

import re
from tasks.task import Harness


class Harness:
    """Selects the 3 most similar training examples using Jaccard token similarity."""

    def __init__(self):
        self.corpus = []
        self.k = 3

    def reset(self):
        pass

    def name(self):
        return "few_shot_knn"

    def _tokenize(self, text):
        return set(re.findall(r"\w{2,}", text.lower()))

    def _jaccard(self, a, b):
        ta, tb = self._tokenize(a), self._tokenize(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def build(self, text, label=None):
        if label:
            self.corpus.append({"text": text, "label": label})
            if len(self.corpus) > 50:
                self.corpus.pop(0)
            return f"Classify: {text}\nLabel: {label}"
        # Select top-k most similar from corpus
        if not self.corpus:
            return f"Classify: {text}\nLabel:"
        ranked = sorted(self.corpus, key=lambda e: self._jaccard(text, e["text"]), reverse=True)
        top = ranked[: self.k]
        ctx = "\n".join([f"Example: {e['text']} → {e['label']}" for e in top])
        return f"{ctx}\nClassify: {text}\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
