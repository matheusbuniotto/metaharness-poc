"""Chain-of-thought harness: adds 'think step by step' before answering."""

from tasks.task import Harness


class Harness:
    def reset(self):
        pass

    def name(self):
        return "chain_of_thought"

    def build(self, text, label=None):
        if label:
            return f"Classify the following. Think step by step.\nText: {text}\nLabel: {label}"
        return f"Classify the following. Think step by step.\nText: {text}\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
