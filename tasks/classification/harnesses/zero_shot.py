"""Zero-shot harness: no context, just the input text."""

from tasks.task import Harness


class Harness:
    def reset(self):
        pass

    def name(self):
        return "zero_shot"

    def build(self, text, label=None):
        if label:
            return f"Classify: {text}\nLabel: {label}"
        return f"Classify: {text}\nLabel:"

    def score(self, output, label):
        # Accept if output starts with the label
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
