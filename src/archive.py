"""
Archive module — filesystem-backed candidate store for Meta-Harness.

Stores all candidate harnesses as directories containing:
  harness.py   — the source code
  scores.json  — evaluation metrics
  trace.json   — per-example execution log
  metadata.json — candidate id, name, iteration

The proposer reads directly from this filesystem using shell tools
(grep, cat, ls) — same as a developer inspecting a codebase.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


ARCHIVE_DIR = Path("archive")
CANDIDATES_DIR = ARCHIVE_DIR / "candidates"
STATE_FILE = ARCHIVE_DIR / "search_state.json"
PARETO_FILE = ARCHIVE_DIR / "pareto_frontier.json"


@dataclass
class CandidateRecord:
    id: str
    name: str
    harness_file: str
    iteration: int
    scores: dict[str, Any]
    trace: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def init_archive(base_dir: Path | str | None = None) -> Path:
    """Create or reset the archive directory structure."""
    base = Path(base_dir) if base_dir else ARCHIVE_DIR
    candidates = base / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)

    state = base / "search_state.json"
    if not state.exists():
        save_state(base, {"iteration": 0, "population_size": 0, "run_id": _ts()})

    pareto = base / "pareto_frontier.json"
    if not pareto.exists():
        save_pareto_frontier(base, [])

    return base


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def save_candidate(
    archive_dir: Path,
    candidate_id: str,
    name: str,
    harness_code: str,
    scores: dict[str, Any],
    trace: dict[str, Any],
    iteration: int,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a new candidate to the archive filesystem."""
    cdir = archive_dir / "candidates" / candidate_id
    cdir.mkdir(parents=True, exist_ok=True)

    (cdir / "harness.py").write_text(harness_code)
    (cdir / "scores.json").write_text(json.dumps(scores, indent=2))
    (cdir / "trace.json").write_text(json.dumps(trace, indent=2))

    meta = {
        "candidate_id": candidate_id,
        "name": name,
        "iteration": iteration,
        "archived_at": datetime.now().isoformat(),
        **(metadata or {}),
    }
    (cdir / "metadata.json").write_text(json.dumps(meta, indent=2))

    return cdir


def save_state(archive_dir: Path, state: dict) -> None:
    (archive_dir / "search_state.json").write_text(json.dumps(state, indent=2))


def get_state(archive_dir: Path) -> dict:
    return _load_json(archive_dir / "search_state.json")


def increment_iteration(archive_dir: Path) -> int:
    state = get_state(archive_dir)
    state["iteration"] = state.get("iteration", 0) + 1
    save_state(archive_dir, state)
    return state["iteration"]


def get_all_candidates(archive_dir: Path) -> list[CandidateRecord]:
    """Load all candidates from the archive."""
    cdir = archive_dir / "candidates"
    if not cdir.exists():
        return []

    records = []
    for d in sorted(cdir.iterdir()):
        if not d.is_dir():
            continue
        scores = _load_json(d / "scores.json")
        trace = _load_json(d / "trace.json")
        meta = _load_json(d / "metadata.json")

        records.append(
            CandidateRecord(
                id=meta.get("candidate_id", d.name),
                name=meta.get("name", d.name),
                harness_file=str(d / "harness.py"),
                iteration=meta.get("iteration", 0),
                scores=scores,
                trace=trace,
                metadata=meta,
            )
        )
    return records


def get_pareto_frontier(archive_dir: Path) -> list[CandidateRecord]:
    """Return candidates on the accuracy–cost Pareto frontier."""
    candidates = get_all_candidates(archive_dir)
    if not candidates:
        return []

    # Sort by accuracy descending, keep if context cost is lower
    by_acc = sorted(candidates, key=lambda c: c.scores.get("accuracy", 0), reverse=True)

    frontier = []
    min_cost = float("inf")
    for c in by_acc:
        cost = c.scores.get("context_tokens_avg", float("inf"))
        if cost < min_cost:
            frontier.append(c)
            min_cost = cost

    save_pareto_frontier(archive_dir, frontier)
    return frontier


def save_pareto_frontier(archive_dir: Path, frontier: list[CandidateRecord]) -> None:
    data = [c.to_dict() for c in frontier]
    (archive_dir / "pareto_frontier.json").write_text(json.dumps(data, indent=2))


def get_proposer_context(archive_dir: Path) -> str:
    """
    Build a directory-listing summary of the archive for the proposer.
    The proposer should then use grep/cat to read files directly —
    this summary is just a directory listing, not full content.
    """
    candidates = get_all_candidates(archive_dir)
    lines = [
        f"Archive contains {len(candidates)} candidate(s):",
        "",
    ]
    for c in sorted(candidates, key=lambda x: x.iteration):
        lines.append(
            f"  [{c.id}] {c.name}  (iter={c.iteration})"
            f"  acc={c.scores.get('accuracy', 'N/A')}"
            f"  cost={c.scores.get('context_tokens_avg', 'N/A')}"
        )
        lines.append(f"    code: {c.harness_file}")
        if c.trace:
            n_examples = len(c.trace.get("examples", []))
            lines.append(f"    trace: {n_examples} examples evaluated")
        lines.append("")

    if not candidates:
        lines.append("(empty — this is the first candidate)")
    else:
        frontier = get_pareto_frontier(archive_dir)
        lines.append(f"Pareto frontier ({len(frontier)} harnesses):")
        for c in frontier:
            lines.append(
                f"  {c.id} {c.name}: acc={c.scores.get('accuracy', 0):.3f}"
                f"  cost={c.scores.get('context_tokens_avg', 0):.1f}"
            )

    return "\n".join(lines)


def grep_archive(archive_dir: Path, pattern: str) -> str:
    """Grep across all harness source files in the archive."""
    import subprocess

    cdir = archive_dir / "candidates"
    if not cdir.exists():
        return ""

    try:
        result = subprocess.run(
            ["grep", "-rn", pattern, str(cdir)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout or ""
    except Exception as e:
        return f"(grep error: {e})"
