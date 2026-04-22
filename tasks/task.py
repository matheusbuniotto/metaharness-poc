# tasks/task.py — re-exports the task interface from src.task
# This file exists so harness files can use: from tasks.task import Harness

import sys
from pathlib import Path

# src/ is a sibling of tasks/, add parent to path so we can import src.task
_parent = str(Path(__file__).parent.parent)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from src.task import Harness, Task, Example, EvaluationResult, ModelProvider

__all__ = ["Harness", "Task", "Example", "EvaluationResult", "ModelProvider"]
