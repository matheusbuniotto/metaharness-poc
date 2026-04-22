"""Few-shot harness: 3 random examples from training set."""

from tasks.task import Harness


class Harness:
    def __init__(self):
        self.examples = []

    def reset(self):
        self.examples = []

    def name(self):
        return "few_shot_random"

    def build(self, text, label=None):
        if label:
            self.examples.append({"text": text, "label": label})
            # Keep last 3
            if len(self.examples) > 3:
                self.examples.pop(0)
            return f"Classify: {text}\nLabel: {label}"
        # Few-shot context
        ctx = "\n".join([f"Example: {e['text']} → {e['label']}" for e in self.examples])
        return f"{ctx}\nClassify: {text}\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
