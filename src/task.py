"""
Task definitions for Meta-Harness.

A Task defines:
  - A dataset (train/test split)
  - How to run an LLM through a harness
  - How to score the output
  - What metrics to report

The harness is the variable being optimized — the task is fixed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Harness interface
# ---------------------------------------------------------------------------


class Harness(ABC):
    """
    The harness interface. All candidate harnesses must implement this.

    A harness wraps an LLM and determines what context the model sees.
    It is stateful: reset() is called before each new task instance,
    and build() is called for every labeled example and every query.
    """

    @abstractmethod
    def reset(self) -> None:
        """Called before processing a new task instance. Re-initialize state."""
        ...

    @abstractmethod
    def build(self, text: str, label: str | None = None) -> str:
        """
        Build the prompt for the model.

        Args:
            text:  The input text (e.g. a sentence to classify)
            label: The ground-truth label, if known (during training/few-shot
                   construction). Pass None at inference time.

        Returns:
            The full prompt to send to the model.
        """
        ...

    @abstractmethod
    def score(self, output: str, label: str) -> float:
        """
        Score a model output against the ground truth.

        Args:
            output: The model's raw output string
            label:  The ground-truth label

        Returns:
            1.0 for correct, 0.0 for incorrect.
        """
        ...

    def name(self) -> str:
        """Human-readable harness name. Defaults to class name."""
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Task interface
# ---------------------------------------------------------------------------


@dataclass
class Example:
    text: str
    label: str
    prediction: str | None = None
    score: float | None = None
    prompt: str | None = None
    output: str | None = None
    context_tokens: int = 0


@dataclass
class EvaluationResult:
    accuracy: float
    f1: float | None
    precision: float | None
    recall: float | None
    context_tokens_avg: float
    examples: list[Example]
    label_distribution: dict[str, int]
    error_analysis: list[dict] | None = None


class Task(ABC):
    """Fixed task that harnesses are evaluated against."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def get_test_examples(self) -> list[Example]:
        """Return the held-out test set."""
        ...

    @abstractmethod
    def get_train_examples(self, k: int = 0) -> list[Example]:
        """
        Return up to k training examples for few-shot / memory construction.
        If k == 0, return all training examples.
        """
        ...

    @abstractmethod
    def run_harness(
        self,
        harness: Harness,
        examples: list[Example] | None = None,
        model: Any = None,
        max_examples: int | None = None,
    ) -> EvaluationResult:
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Estimate token count for a string."""
        ...


class ModelProvider(ABC):
    """Interface for an LLM. Abstracts away the provider (OpenAI, Anthropic, mock)."""

    @abstractmethod
    def complete(self, prompt: str, **kwargs: Any) -> str:
        """Send a prompt and return the model's raw output string."""
        ...
