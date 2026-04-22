"""Meta-context harness: maintains and periodically summarizes seen examples.

Inspired by ACE (Agentic Context Engineering). Stores examples, periodically
summarizes the distribution, and uses the summary as context.
"""

from tasks.task import Harness


class Harness:
    """
    Builds context by maintaining a running set of labeled examples.
    After every 3 new examples, updates a summary line that goes at the top
    of the prompt. The summary is the "meta-context" — a description of
    what has been seen so far, rather than all raw examples.
    """

    def __init__(self):
        self.examples = []
        self.summary = "No examples seen."

    def reset(self):
        self.examples = []
        self.summary = "No examples seen."

    def name(self):
        return "meta_context"

    def _update_summary(self):
        if len(self.examples) >= 3:
            labels = {}
            for e in self.examples:
                labels[e["label"]] = labels.get(e["label"], 0) + 1
            label_str = ", ".join([f"{n} {l}" for l, n in labels.items()])
            self.summary = f"Summary ({len(self.examples)} examples): {label_str}"

    def build(self, text, label=None):
        if label:
            self.examples.append({"text": text, "label": label})
            self._update_summary()
            return f"Classify: {text}\nLabel: {label}"
        # Build prompt with summary + last 3 raw examples
        ctx = f"Context: {self.summary}\n"
        ctx += "\n".join([f"Example: {e['text'][:80]} → {e['label']}" for e in self.examples[-3:]])
        return f"{ctx}\nClassify: {text}\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
