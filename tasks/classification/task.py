"""
Classification task for Meta-Harness POC.

Provides three synthetic text classification datasets:
  - sentiment: positive/negative product reviews
  - topic: technology/science/business news classification (3 classes)
  - spam: spam vs legitimate messages

These are generated programmatically so the task runs without external dependencies.
"""

from __future__ import annotations

import random
import re
from typing import Any

from ..task import Task, Example, EvaluationResult


# ---------------------------------------------------------------------------
# Dataset generators
# ---------------------------------------------------------------------------

def _seed():
    random.seed(42)

SENTIMENT_DATA = [
    ("This product is absolutely amazing! Best purchase I've ever made.", "POSITIVE"),
    ("Terrible quality, broke after one week. Do not buy.", "NEGATIVE"),
    ("Pretty good for the price. Does what it's supposed to do.", "POSITIVE"),
    ("Completely useless. Waste of money.", "NEGATIVE"),
    ("Love it! Would buy again.", "POSITIVE"),
    ("Horrible experience. The worst.", "NEGATIVE"),
    ("Exceeded expectations. Highly recommended.", "POSITIVE"),
    ("Not worth it. Cheaper alternatives work better.", "NEGATIVE"),
    ("Solid product. Good value.", "POSITIVE"),
    ("Awful. Don't waste your time.", "NEGATIVE"),
    ("Perfect for my needs. Very satisfied.", "POSITIVE"),
    ("Disappointed. Expected more for this price.", "NEGATIVE"),
    ("Fantastic! Five stars all around.", "POSITIVE"),
    ("Mediocre at best. Nothing special.", "NEGATIVE"),
    ("Great product, fast shipping too.", "POSITIVE"),
    ("Broken on arrival. Return process was a nightmare.", "NEGATIVE"),
    ("Impressed with the quality. Will order again.", "POSITIVE"),
    ("Terrible customer service and defective product.", "NEGATIVE"),
    ("Works exactly as described. Very happy.", "POSITIVE"),
    ("Failed within days. Very poor build quality.", "NEGATIVE"),
    ("Excellent! This is the second one I've bought.", "POSITIVE"),
    ("Unsatisfied. The product doesn't match the description.", "NEGATIVE"),
    ("Amazing value. Can't believe how cheap it is for this quality.", "POSITIVE"),
    ("Ridiculous. Completely overhyped.", "NEGATIVE"),
    ("Reliable and well-made. Good purchase.", "POSITIVE"),
    ("Avoid. The worst experience with this brand.", "NEGATIVE"),
    ("Perfect in every way. Will recommend to friends.", "POSITIVE"),
    ("Subpar performance. Not worth the cost.", "NEGATIVE"),
    ("Very happy with this. Does the job well.", "POSITIVE"),
    ("Extremely dissatisfied. Save your money.", "NEGATIVE"),
    ("Wonderful product! Very thoughtful design.", "POSITIVE"),
    ("Not good. Had to return it.", "NEGATIVE"),
    ("High quality and fast delivery. Very pleased.", "POSITIVE"),
    ("Poor quality control. Received a used item.", "NEGATIVE"),
    ("Love the design and functionality. Great buy.", "POSITIVE"),
    ("Waste of money. Buy something else.", "NEGATIVE"),
    ("Highly recommend this to anyone looking.", "POSITIVE"),
    ("Unhappy. The product was damaged.", "NEGATIVE"),
    ("Exactly what I needed. Very practical.", "POSITIVE"),
    ("Unacceptable quality for this price.", "NEGATIVE"),
]  # 40 examples

TOPIC_DATA = [
    ("Apple releases new MacBook Pro with M4 chip", "TECH"),
    ("Federal Reserve raises interest rates by 25 basis points", "BUSINESS"),
    ("New telescope discovers galaxy cluster 13 billion light years away", "SCIENCE"),
    ("Google announces breakthrough in quantum computing", "TECH"),
    ("Stock market hits record high amid strong earnings", "BUSINESS"),
    ("Scientists develop new vaccine for malaria", "SCIENCE"),
    ("Tesla unveils next-generation autonomous driving", "TECH"),
    ("Oil prices surge on Middle East supply concerns", "BUSINESS"),
    ("CERN physicists detect new subatomic particle", "SCIENCE"),
    ("Microsoft releases new Azure AI services", "TECH"),
    ("Amazon workers vote to authorize strike", "BUSINESS"),
    ("NASA confirms water ice on Mars surface", "SCIENCE"),
    ("Meta launches new VR headset for consumers", "TECH"),
    ("Unemployment rate drops to 3.8 percent", "BUSINESS"),
    ("Gene therapy shows promise for treating blindness", "SCIENCE"),
    ("Samsung develops new flexible display technology", "TECH"),
    ("Cryptocurrency market cap exceeds 3 trillion", "BUSINESS"),
    ("Researchers create artificial photosynthesis system", "SCIENCE"),
    ("Intel announces 2nm chip manufacturing process", "TECH"),
    ("IMF forecasts global economic growth at 3.2 percent", "BUSINESS"),
    ("Climate scientists map new ocean current patterns", "SCIENCE"),
    ("OpenAI releases new version of GPT model", "TECH"),
    ("Major bank announces layoffs amid restructuring", "BUSINESS"),
    ("Biologists discover new species in deep ocean", "SCIENCE"),
    ("Sony unveils new PlayStation 6 gaming console", "TECH"),
    ("Retail sales rise 0.6 percent in latest report", "BUSINESS"),
    ("Quantum sensors detect gravitational wave signals", "SCIENCE"),
    ("Nvidia announces new GPU architecture for AI", "TECH"),
    ("Real estate prices continue to climb nationwide", "BUSINESS"),
    ("Fusion energy experiment sets new record", "SCIENCE"),
    ("Apple invests in new AR glasses development", "TECH"),
    ("Central banks coordinate on digital currency standards", "BUSINESS"),
    ("New antibiotic resistant bacteria strain identified", "SCIENCE"),
    ("AMD launches new server processors", "TECH"),
    ("Global shipping costs drop amid supply normalization", "BUSINESS"),
    ("Biotech firm clones endangered species successfully", "SCIENCE"),
    ("Dell expands AI infrastructure offerings", "TECH"),
    ("Consumer spending remains strong despite inflation", "BUSINESS"),
    ("CRISPR technique treats genetic disorder in patients", "SCIENCE"),
    ("TSMC begins production of 1.4nm chips", "TECH"),
]  # 40 examples

SPAM_DATA = [
    ("Congratulations! You've won a free iPhone. Click here to claim.", "SPAM"),
    ("Team meeting at 3pm in conference room B.", "NOT_SPAM"),
    ("Dear customer, your account has been compromised. Verify your details now.", "SPAM"),
    ("Project deadline is next Friday. Please submit your reports.", "NOT_SPAM"),
    ("You have been selected for a free vacation. Call now!", "SPAM"),
    ("Thanks for your help on the presentation. It was great.", "NOT_SPAM"),
    ("URGENT: Your package is waiting. Pay shipping fee to receive.", "SPAM"),
    ("Can you review the attached document by tomorrow?", "NOT_SPAM"),
    ("Earn $5000 per week working from home. No experience needed.", "SPAM"),
    ("Reminder: dentist appointment next Tuesday at 2pm.", "NOT_SPAM"),
    ("Your computer may be infected. Download our software to fix it now.", "SPAM"),
    ("Quarterly report looks good. Let's discuss in the meeting.", "NOT_SPAM"),
    ("FREE Gift! Just pay shipping and handling. Limited time only.", "SPAM"),
    ("Please update your password in the settings panel.", "NOT_SPAM"),
    ("You've been pre-approved for a credit card. Apply now!", "SPAM"),
    ("Flight confirmation: your ticket to NYC is booked.", "NOT_SPAM"),
    ("Make money fast! Click this link to start today.", "SPAM"),
    ("Dinner was great yesterday. See you next week.", "NOT_SPAM"),
    ("Act now! Last chance to claim your prize. Call 555-0123.", "SPAM"),
    ("The server maintenance is scheduled for Saturday.", "NOT_SPAM"),
    ("Exclusive offer for you! 80% off all products. Use code SAVE80.", "SPAM"),
    ("Your monthly subscription has been renewed successfully.", "NOT_SPAM"),
    ("Low interest loan available. Approval guaranteed. Call us.", "SPAM"),
    ("Let's schedule a call to discuss the new project requirements.", "NOT_SPAM"),
    ("Your PayPal account has been limited. Verify your identity.", "SPAM"),
    ("Great working with you on the proposal. The client loved it.", "NOT_SPAM"),
    ("You have 1 new voicemessage. Listen now by calling our number.", "SPAM"),
    ("The quarterly financials are ready for your review.", "NOT_SPAM"),
    ("Congratulations! Your email was randomly selected as the winner.", "SPAM"),
    ("Please review the attached contract and sign by Friday.", "NOT_SPAM"),
    ("Get rich quick! This one trick will change your life.", "SPAM"),
    ("Let me know if you need anything else from me.", "NOT_SPAM"),
    ("Your computer has won a sweepstakes! Claim your prize now.", "SPAM"),
    ("The files you requested are in the shared drive.", "NOT_SPAM"),
    ("Act immediately to avoid account suspension. Click here now.", "SPAM"),
    ("Great presentation yesterday. The team was impressed.", "NOT_SPAM"),
    ("Double your money in 30 days! Invest with us today.", "SPAM"),
    ("The venue for the conference has been confirmed.", "NOT_SPAM"),
    ("FREE adult content here. Click before it expires!", "SPAM"),
    ("Please complete the onboarding form before your start date.", "NOT_SPAM"),
]  # 40 examples


DATASETS = {
    "sentiment": SENTIMENT_DATA,
    "topic": TOPIC_DATA,
    "spam": SPAM_DATA,
}


# ---------------------------------------------------------------------------
# Classification task
# ---------------------------------------------------------------------------


class ClassificationTask(Task):
    """
    Online text classification task.

    The harness receives examples one at a time (as in the paper's setting),
    builds context, and is evaluated on a held-out test set.
    """

    def __init__(
        self,
        datasets: list[str] | None = None,
        test_size: float = 0.2,
        seed: int = 42,
    ):
        datasets = datasets or ["sentiment", "topic", "spam"]
        self.datasets = datasets
        self.test_size = test_size
        self.seed = seed

        random.seed(seed)

        # Load and split all requested datasets
        self._all_examples: list[Example] = []
        for name in datasets:
            rows = DATASETS[name]
            random.shuffle(rows)
            n_test = max(1, int(len(rows) * test_size))
            train, test = rows[n_test:], rows[:n_test]
            for text, label in train:
                self._all_examples.append(Example(text=text, label=label))
            for text, label in test:
                self._all_examples.append(Example(text=text, label=label))

        self._train: list[Example] = [
            e for e in self._all_examples
            if e.label in [row[1] for row in DATASETS.get(datasets[0], [])]
        ]
        # Re-split
        all_by_dataset = {}
        for name in datasets:
            rows = DATASETS[name]
            random.shuffle(rows)
            n_test = max(1, int(len(rows) * test_size))
            all_by_dataset[name] = {"train": rows[n_test:], "test": rows[:n_test]}

        self._train_examples: list[Example] = []
        self._test_examples: list[Example] = []
        for name, splits in all_by_dataset.items():
            for text, label in splits["train"]:
                self._train_examples.append(Example(text=text, label=label))
            for text, label in splits["test"]:
                self._test_examples.append(Example(text=text, label=label))

        random.seed(seed)

    @property
    def name(self) -> str:
        return f"classification({','.join(self.datasets)})"

    def get_test_examples(self) -> list[Example]:
        return list(self._test_examples)

    def get_train_examples(self, k: int = 0) -> list[Example]:
        if k == 0:
            return list(self._train_examples)
        return list(self._train_examples[:k])

    def run_harness(
        self,
        harness,
        examples: list[Example] | None = None,
        model: Any = None,
        max_examples: int | None = None,
    ) -> EvaluationResult:
        from ..evaluator import evaluate
        return evaluate(harness, self, model=model, max_examples=max_examples)

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)
