"""
Evaluator: runs a harness against a task and produces evaluation metrics + trace.

The evaluator is the "sensor" layer — it measures, the harness gets measured.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Harness loading
# ---------------------------------------------------------------------------


def load_harness_from_file(path: str | Path) -> Any:
    """
    Dynamically load a Harness subclass from a Python file.

    The harness file is loaded with the project root on sys.path,
    so 'from tasks.task import Harness' resolves correctly.
    """
    path = Path(path)

    # Ensure project root is on path so harness files can import tasks.task
    project_root = str(path.resolve().parent.parent)  # .../tasks/classification/harnesses -> project root
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    spec = importlib.util.spec_from_file_location("harness_module", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load harness from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["harness_module"] = module
    spec.loader.exec_module(module)

    # Find the first class named 'Harness' (the interface is by convention, not inheritance)
    harness_class = None
    for name in dir(module):
        cls = getattr(module, name, None)
        if isinstance(cls, type) and cls.__name__ == "Harness":
            harness_class = cls
            break

    if harness_class is None:
        classes_in_module = [
            name for name in dir(module)
            if isinstance(getattr(module, name, None), type)
        ]
        raise ValueError(
            f"No class named 'Harness' found in {path}. "
            f"Classes found: {classes_in_module}"
        )

    return harness_class()


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    """
    Rough token estimate: ~4 chars per token.
    Matches the paper's observation that token counts are the main cost driver.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Core evaluator
# ---------------------------------------------------------------------------


def evaluate(
    harness: Any,
    task: Any,
    model: Any = None,
    max_examples: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Run a harness on a task and return a dict with metrics + full trace.

    Returns a dict with keys:
      accuracy, f1, precision, recall,
      context_tokens_avg, total_context_tokens,
      examples (list of per-example dicts),
      label_distribution, evaluation_time_seconds
    """
    # Get test examples
    test_examples = task.get_test_examples()
    if max_examples:
        test_examples = test_examples[:max_examples]

    # Reset harness state
    harness.reset()

    # Prime with training examples (for harnesses that use them)
    train_examples = task.get_train_examples(k=0)
    for ex in train_examples:
        prompt = harness.build(ex.text, label=ex.label)
        # The harness's build() method adds examples to its internal state
        # For zero-shot: nothing happens

    # Run evaluation
    evaluated = []
    total_context_tokens = 0
    correct = 0
    label_counts = {}
    error_examples = []

    start_time = time.time()

    for ex in test_examples:
        prompt = harness.build(ex.text, label=None)  # no label at inference
        context_tokens = count_tokens(prompt)

        # Get model output
        if model:
            output = model.complete(prompt)
        else:
            output = _mock_complete(harness, ex.text, ex.label)

        # Score
        score = harness.score(output, ex.label)

        # Update label distribution
        label_counts[ex.label] = label_counts.get(ex.label, 0) + 1

        evaluated.append({
            "text": ex.text,
            "label": ex.label,
            "prediction": output.strip(),
            "score": score,
            "prompt": prompt,
            "output": output,
            "context_tokens": context_tokens,
        })

        total_context_tokens += context_tokens
        if score > 0.5:
            correct += 1
        else:
            error_examples.append({
                "text": ex.text[:100],
                "label": ex.label,
                "prediction": output.strip()[:100],
            })

        if verbose:
            status = "PASS" if score > 0.5 else "FAIL"
            print(f"  [{status}] {ex.text[:50]}... -> {output.strip()[:30]} (gt={ex.label})")

    elapsed = time.time() - start_time

    n = len(evaluated)
    accuracy = correct / n if n > 0 else 0.0

    # Simple F1 (binary)
    f1, precision, recall = _binary_f1(evaluated)

    avg_tokens = total_context_tokens / n if n > 0 else 0

    return {
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4) if f1 is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "context_tokens_avg": round(avg_tokens, 1),
        "total_context_tokens": total_context_tokens,
        "n_examples": n,
        "evaluation_time_seconds": round(elapsed, 2),
        "examples": evaluated,
        "label_distribution": label_counts,
        "error_analysis": error_examples[:10],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _binary_f1(examples: list[dict]) -> tuple[float, float, float]:
    """Compute F1 for binary classification. Treats first-seen label as positive."""
    if not examples:
        return 0.0, 0.0, 0.0

    labels = list({e["label"] for e in examples})
    positive_label = labels[0] if len(labels) <= 2 else labels[0]

    tp = sum(1 for e in examples if e["label"] == positive_label and e["score"] and e["score"] > 0.5)
    fp = sum(1 for e in examples if e["label"] != positive_label and e["score"] and e["score"] > 0.5)
    fn = sum(1 for e in examples if e["label"] == positive_label and (not e["score"] or e["score"] <= 0.5))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return f1, precision, recall


def _mock_complete(harness: Any, text: str, label: str) -> str:
    """
    Mock LLM: returns the correct label with ~80% accuracy.
    Deterministic based on text + harness name hash.
    """
    import hashlib

    h = hashlib.md5((text + (harness.name() if hasattr(harness, "name") else "")).encode()).hexdigest()
    # Flip 20% of predictions
    if int(h[:8], 16) % 5 == 0:
        return "NEGATIVE" if label == "POSITIVE" else "POSITIVE"
    return label
