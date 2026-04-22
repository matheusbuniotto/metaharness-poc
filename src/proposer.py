"""
Proposer: the agentic coding system that proposes new harness candidates.

The proposer reads the archive filesystem (prior candidates + scores + traces)
and writes new harness source files. It uses grep/cat to selectively inspect
prior candidates — not a monolithic pre-assembled context.

Supported providers:
  - claude-code : Claude Code CLI (Anthropic's agentic coding tool)
  - local       : A local LLM via OpenRouter/OpenAI API
  - template    : Mutation-based proposer (POC fallback)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Proposer interface
# ---------------------------------------------------------------------------


class Proposer(ABC):
    """Base class for a Meta-Harness proposer."""

    @abstractmethod
    def propose(
        self,
        archive_dir: Path,
        task_brief: str,
        harness_interface: str,
        iteration: int,
        n_candidates: int = 1,
    ) -> list[dict]:
        """
        Look at the archive and propose new harness candidate(s).

        Args:
            archive_dir:       Path to the archive filesystem
            task_brief:        Natural-language description of the task
            harness_interface: The Harness class interface (as string)
            iteration:         Current search iteration
            n_candidates:       Number of candidates to generate

        Returns:
            List of dicts with keys: name, source_code, reasoning
        """
        ...


# ---------------------------------------------------------------------------
# Claude Code proposer
# ---------------------------------------------------------------------------


SYSTEM_PROMPT_TEMPLATE = """You are Meta-Harness, an outer-loop optimizer for LLM harnesses.

Your job: look at prior harness candidates (stored in the archive filesystem) and propose improved ones.

## Your workspace
You have a filesystem at ./archive/ containing all prior candidates. Each candidate has:
  - archive/candidates/cNNN/harness.py   — source code
  - archive/candidates/cNNN/scores.json  — evaluation metrics
  - archive/candidates/cNNN/trace.json   — per-example execution log

## Your task brief
{task_brief}

## Harness interface (implement exactly this)
{harness_interface}

## What to do
1. Use grep and cat to inspect prior candidates and their traces
2. Identify patterns in what works / what fails
3. Propose {n} new harness that improves on the best so far
4. Write the new harness to: archive/candidates/cXXX/harness.py

## Important
- Keep the class name unique (e.g. HarnessV2, HarnessImproved)
- Make substantive changes, not just hyperparameter tweaks
- Focus on the strategy that controls what context the model sees
- When you find errors in prior harnesses, trace them back to specific code decisions
- Do NOT use the test set scores — only use search set scores for diagnosis

## Output format
After writing each harness file, output a JSON block:
{{"name": "harness_name", "reasoning": "why this approach"}}
"""


def _find_claude_code() -> str | None:
    """Find claude-code binary."""
    for p in [
        "/opt/homebrew/bin/claude-code",
        "/usr/local/bin/claude-code",
        shutil.which("claude-code"),
    ]:
        if p and Path(p).exists():
            return p
    return None


def _run_claude_code(prompt: str, output_dir: Path | None = None) -> str:
    """Run Claude Code CLI with --print and capture the output."""
    cc_path = _find_claude_code()
    if not cc_path:
        raise RuntimeError("claude-code not found in PATH")

    result = subprocess.run(
        [cc_path, "--print", "--no-input"],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(output_dir or Path.cwd()),
    )
    if result.returncode != 0:
        raise RuntimeError(f"claude-code failed: {result.stderr}")
    return result.stdout


def _parse_json_blocks(output: str) -> list[dict]:
    """Extract JSON blocks from LLM/Claude Code output."""
    results = []
    for match in re.findall(r'\{[^{}]*"name"[^{}]*\}', output, re.DOTALL):
        try:
            results.append(json.loads(match))
        except Exception:
            pass
    return results


# ---------------------------------------------------------------------------
# Local LLM proposer (fallback)
# ---------------------------------------------------------------------------


def _run_local_llm(prompt: str, model: str, api_key: str | None = None) -> str:
    """Call a local/open LLM via OpenAI-compatible API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package not installed (pip install openai)")

    api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are Meta-Harness, a coding agent that proposes LLM harness improvements.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=4096,
    )
    return response.choices[0].message.content


def _parse_llm_output(output: str) -> list[dict]:
    """Extract JSON from LLM output."""
    # Try JSON array first
    match = re.search(r"\[[\s\S]*\]", output)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    # Try single object
    match = re.search(r"\{[\s\S]*\}", output)
    if match:
        try:
            return [json.loads(match.group())]
        except Exception:
            pass
    return [{"name": "unknown", "source_code": output, "reasoning": "parse error"}]


# ---------------------------------------------------------------------------
# Template proposer (POC fallback)
# ---------------------------------------------------------------------------


def _run_template_proposer(
    archive_dir: Path,
    task_brief: str,
    harness_interface: str,
    iteration: int,
    n_candidates: int,
) -> list[dict]:
    """
    Template-based proposer for POC when no coding agent is available.
    Reads prior candidates and cycles through mutation strategies.
    """
    candidates_dir = archive_dir / "candidates"
    existing = sorted(candidates_dir.iterdir()) if candidates_dir.exists() else []
    n_existing = len(existing)

    strategies = [
        ("zero_shot", _make_zero_shot),
        ("few_shot_random", _make_few_shot_random),
        ("few_shot_knn", _make_few_shot_knn),
        ("cot", _make_cot),
        ("meta_context", _make_meta_context),
        ("self_refine", _make_self_refine),
        ("retrieval_augmented", _make_retrieval_augmented),
        ("adaptive", _make_adaptive),
    ]

    results = []
    for i in range(n_candidates):
        strat_name, factory = strategies[(iteration + i) % len(strategies)]
        idx = n_existing + i + 1
        harness_name = f"harness_{strat_name}_v{iteration}"
        source = factory(harness_name, task_brief)
        results.append({
            "name": harness_name,
            "source_code": source,
            "reasoning": f"[template] Applied {strat_name} strategy at iteration {iteration}",
        })

    return results


# ---------------------------------------------------------------------------
# Mutation strategy factories
# ---------------------------------------------------------------------------


def _make_zero_shot(name: str, task_brief: str) -> str:
    return f'''"""Zero-shot harness: no context from training set."""

class Harness:
    def reset(self):
        pass

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            return f"Classify: {{text}}\\nLabel: {{label}}"
        return f"Classify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_few_shot_random(name: str, task_brief: str) -> str:
    return f'''"""Few-shot harness with random examples from training set."""

class Harness:
    def __init__(self):
        self.examples = []

    def reset(self):
        self.examples = []

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            self.examples.append({{"text": text, "label": label}})
            if len(self.examples) > 3:
                self.examples.pop(0)
            return f"Classify: {{text}}\\nLabel: {{label}}"
        ctx = "\\n".join([f"Example: {{e['text']}} → {{e['label']}}" for e in self.examples])
        return f"{{ctx}}\\nClassify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_few_shot_knn(name: str, task_brief: str) -> str:
    return f'''"""Few-shot harness with Jaccard similarity-based example selection."""

import re

class Harness:
    def __init__(self):
        self.corpus = []
        self.k = 3

    def reset(self):
        pass

    def name(self):
        return "{name}"

    def _tokenize(self, text):
        return set(re.findall(r"\\w{{2,}}", text.lower()))

    def _jaccard(self, a, b):
        ta, tb = self._tokenize(a), self._tokenize(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def build(self, text, label=None):
        if label:
            self.corpus.append({{"text": text, "label": label}})
            if len(self.corpus) > 50:
                self.corpus.pop(0)
            return f"Classify: {{text}}\\nLabel: {{label}}"
        if not self.corpus:
            return f"Classify: {{text}}\\nLabel:"
        ranked = sorted(self.corpus, key=lambda e: self._jaccard(text, e["text"]), reverse=True)
        top = ranked[: self.k]
        ctx = "\\n".join([f"Example: {{e['text']}} → {{e['label']}}" for e in top])
        return f"{{ctx}}\\nClassify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_cot(name: str, task_brief: str) -> str:
    return f'''"""Chain-of-thought harness: adds 'think step by step' before answering."""

class Harness:
    def reset(self):
        pass

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            return f"Classify the following. Think step by step.\\nText: {{text}}\\nLabel: {{label}}"
        return f"Classify the following. Think step by step.\\nText: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_meta_context(name: str, task_brief: str) -> str:
    return f'''"""Meta-context harness: maintains and periodically summarizes seen examples."""

class Harness:
    def __init__(self):
        self.examples = []
        self.summary = "No examples seen yet."

    def reset(self):
        self.examples = []
        self.summary = "No examples seen yet."

    def name(self):
        return "{name}"

    def _update_summary(self):
        if len(self.examples) >= 3:
            labels = {{}}
            for e in self.examples:
                labels[e["label"]] = labels.get(e["label"], 0) + 1
            label_str = ", ".join([f"{{n}} {{l}}" for l, n in labels.items()])
            self.summary = f"Summary ({{len(self.examples)}} examples): {{label_str}}"

    def build(self, text, label=None):
        if label:
            self.examples.append({{"text": text, "label": label}})
            self._update_summary()
            return f"Classify: {{text}}\\nLabel: {{label}}"
        ctx = f"Context: {{self.summary}}\\n"
        ctx += "\\n".join([f"Example: {{e['text'][:80]}} → {{e['label']}}" for e in self.examples[-3:]])
        return f"{{ctx}}\\nClassify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_self_refine(name: str, task_brief: str) -> str:
    return f'''"""Self-refine harness: generates an answer, then refines it."""

class Harness:
    def reset(self):
        pass

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            return f"Classify: {{text}}\\nLabel: {{label}}"
        return f"Classify: {{text}}\\nFirst give a quick answer, then briefly explain.\\nLabel:"

    def score(self, output, label):
        first_line = output.strip().split("\\n")[0]
        return 1.0 if first_line.lower().startswith(label.lower()) else 0.0
'''


def _make_retrieval_augmented(name: str, task_brief: str) -> str:
    return f'''"""Retrieval-augmented harness: stores all examples, retrieves at inference."""

class Harness:
    def __init__(self):
        self.corpus = []

    def reset(self):
        pass

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            self.corpus.append({{"text": text, "label": label}})
            return f"Classify: {{text}}\\nLabel: {{label}}"
        if not self.corpus:
            return f"Classify: {{text}}\\nLabel:"
        label_counts = {{}}
        for e in self.corpus:
            label_counts[e["label"]] = label_counts.get(e["label"], 0) + 1
        most_common = max(label_counts, key=label_counts.get)
        ctx = f"Corpus has {{len(self.corpus)}} examples. Most common label: {{most_common}}."
        return f"{{ctx}}\\nClassify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''


def _make_adaptive(name: str, task_brief: str) -> str:
    return f'''"""Adaptive harness: switches strategy based on text length."""

class Harness:
    def __init__(self):
        self.long_examples = []
        self.short_examples = []

    def reset(self):
        pass

    def name(self):
        return "{name}"

    def build(self, text, label=None):
        if label:
            bucket = self.long_examples if len(text) > 100 else self.short_examples
            bucket.append({{"text": text, "label": label}})
            if len(bucket) > 5:
                bucket.pop(0)
            return f"Classify: {{text}}\\nLabel: {{label}}"
        examples = self.long_examples if len(text) > 100 else self.short_examples
        ctx = "\\n".join([f"Example: {{e['text'][:60]}} → {{e['label']}}" for e in examples[-3:]])
        strategy = "detailed reasoning" if len(text) > 100 else "quick classification"
        return f"Strategy: {{strategy}}\\n{{ctx}}\\nClassify: {{text}}\\nLabel:"

    def score(self, output, label):
        return 1.0 if output.strip().lower().startswith(label.lower()) else 0.0
'''
