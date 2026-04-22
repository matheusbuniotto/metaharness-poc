#!/usr/bin/env python3
"""
Meta-Harness: outer-loop search over LLM harness code.

Usage:
    python meta_harness.py --config config.yaml --iterations 20
    python meta_harness.py --config config.yaml --mock      # mock LLM, fast test
    python meta_harness.py --config config.yaml --dry-run   # proposer only, no eval
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

import yaml

# Support both `python meta_harness.py` and `python -m src.meta_harness`
if __name__ == "__main__" or not __package__:
    # Running as a script — add parent dir to path
    _parent = str(Path(__file__).parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)
    from src.archive import (
        init_archive,
        save_candidate,
        get_state,
        increment_iteration,
        get_all_candidates,
        get_pareto_frontier,
        get_proposer_context,
        grep_archive,
        CandidateRecord,
    )
    from src.task import Harness, Task, ModelProvider
    from src.evaluator import evaluate, load_harness_from_file, count_tokens
    from src.proposer import _run_template_proposer, _run_claude_code
else:
    # Running as a module
    from .archive import (
        init_archive,
        save_candidate,
        get_state,
        increment_iteration,
        get_all_candidates,
        get_pareto_frontier,
        get_proposer_context,
        grep_archive,
        CandidateRecord,
    )
    from .task import Harness, Task, ModelProvider
    from .evaluator import evaluate, load_harness_from_file, count_tokens
    from .proposer import _run_template_proposer, _run_claude_code


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Mock LLM (for --mock mode)
# ---------------------------------------------------------------------------


class MockModel(ModelProvider):
    """Deterministic mock that returns the correct label ~80% of the time."""

    def complete(self, prompt: str, **kwargs) -> str:
        import hashlib

        h = hashlib.md5(prompt.encode()).hexdigest()
        # Flip with 20% probability
        labels = ["POSITIVE", "NEGATIVE"]
        label = labels[int(h[:8], 16) % 2]
        if int(h[:8], 16) % 5 == 0:
            label = labels[1 - labels.index(label)]
        return label


# ---------------------------------------------------------------------------
# Main search loop
# ---------------------------------------------------------------------------


def run_search(
    config: dict,
    iterations: int,
    mock: bool = False,
    dry_run: bool = False,
    max_examples: int | None = None,
    verbose: bool = False,
) -> dict:
    """Run the Meta-Harness outer-loop search."""

    # Resolve paths relative to config file location
    base_dir = Path(config.get("_base_dir", "."))
    archive_dir = base_dir / config["output"]["archive_dir"]
    task_name = config["task"]
    task_config = config.get("task_config", {})

    # Initialize archive
    init_archive(archive_dir)
    print(f"[Meta-Harness] Archive: {archive_dir}")
    print(f"[Meta-Harness] Task: {task_name}")
    print(f"[Meta-Harness] Iterations: {iterations}")
    print(f"[Meta-Harness] Mock mode: {mock}")
    print()

    # Load task
    task = _load_task(task_name, task_config)
    model = None if mock else _load_model(config["model"])

    # Initialize proposer
    proposer_cfg = config.get("proposer", {})
    proposer_provider = proposer_cfg.get("provider", "template")

    # Load initial population into archive
    pop_init_path = base_dir / config["search"]["population_init"]
    if pop_init_path.exists():
        print(f"[Meta-Harness] Loading initial population from {pop_init_path}")
        for harness_file in sorted(pop_init_path.glob("*.py")):
            if harness_file.name.startswith("_"):
                continue
            try:
                harness = load_harness_from_file(harness_file)
                print(f"  Evaluating initial: {harness.name()}")
                result = evaluate(harness, task, model=model, max_examples=max_examples, verbose=False)
                cid = _next_cid(archive_dir)
                save_candidate(
                    archive_dir=archive_dir,
                    candidate_id=cid,
                    name=harness.name(),
                    harness_code=harness_file.read_text(),
                    scores={
                        "accuracy": result["accuracy"],
                        "f1": result.get("f1"),
                        "context_tokens_avg": result["context_tokens_avg"],
                    },
                    trace={"examples": result["examples"]},
                    iteration=0,
                    metadata={"source": "initial_population", "file": str(harness_file)},
                )
                print(f"  → acc={result['accuracy']:.3f}  cost={result['context_tokens_avg']:.1f}")
            except Exception as e:
                print(f"  ✗ Failed to load {harness_file.name}: {e}")
        print()

    # Search loop
    state = get_state(archive_dir)
    start_iter = state.get("iteration", 0)

    for t in range(start_iter + 1, iterations + 1):
        print(f"{'='*60}")
        print(f"[{t}/{iterations}] META-HARNESS ITERATION")
        print(f"{'='*60}")

        # 1. Build proposer context from archive
        proposer_ctx = get_proposer_context(archive_dir)
        task_brief = _build_task_brief(task)
        harness_iface = _get_harness_interface()

        print(f"\n[Proposer] Reading archive ({len(get_all_candidates(archive_dir))} candidates)...")

        # 2. Run proposer
        try:
            if proposer_provider == "claude-code":
                candidates = _propose_with_claude(
                    archive_dir, task_brief, harness_iface, t, config["search"]["candidates_per_iteration"]
                )
            elif proposer_provider == "local":
                candidates = _propose_with_local(
                    archive_dir, task_brief, harness_iface, t,
                    config["search"]["candidates_per_iteration"],
                    proposer_cfg,
                )
            else:
                candidates = _run_template_proposer(
                    archive_dir, task_brief, harness_iface, t,
                    config["search"]["candidates_per_iteration"],
                )
        except Exception as e:
            print(f"[Proposer] Failed ({proposer_provider}): {e}")
            print("[Proposer] Falling back to template proposer")
            candidates = _run_template_proposer(
                archive_dir, task_brief, harness_iface, t,
                config["search"]["candidates_per_iteration"],
            )

        print(f"[Proposer] Generated {len(candidates)} candidate(s)")

        # 3. Evaluate each candidate
        for cand in candidates:
            cid = _next_cid(archive_dir)
            cdir = archive_dir / "candidates" / cid
            cdir.mkdir(parents=True, exist_ok=True)

            harness_path = cdir / "harness.py"
            harness_path.write_text(cand["source_code"])
            print(f"\n  [{cid}] {cand.get('name', 'unnamed')}")
            if "reasoning" in cand:
                print(f"      Reasoning: {cand['reasoning'][:100]}")

            if dry_run:
                print("      [dry-run] skipping evaluation")
                scores = {"accuracy": 0.0, "f1": None, "context_tokens_avg": 0.0}
                trace = {}
            else:
                try:
                    harness = load_harness_from_file(harness_path)
                    result = evaluate(harness, task, model=model, max_examples=max_examples, verbose=verbose)
                    scores = {
                        "accuracy": result["accuracy"],
                        "f1": result.get("f1"),
                        "context_tokens_avg": result["context_tokens_avg"],
                        "total_context_tokens": result["total_context_tokens"],
                    }
                    trace = {"examples": result["examples"], "error_analysis": result.get("error_analysis", [])}
                    print(f"      acc={result['accuracy']:.3f}  cost={result['context_tokens_avg']:.1f}  time={result['evaluation_time_seconds']:.1f}s")
                except Exception as e:
                    print(f"      ✗ Evaluation error: {e}")
                    scores = {"accuracy": 0.0, "f1": None, "context_tokens_avg": 0.0, "error": str(e)}
                    trace = {}

            # Archive
            save_candidate(
                archive_dir=archive_dir,
                candidate_id=cid,
                name=cand.get("name", f"candidate_{cid}"),
                harness_code=cand["source_code"],
                scores=scores,
                trace=trace,
                iteration=t,
                metadata={
                    "proposer_reasoning": cand.get("reasoning", ""),
                    "proposer_provider": proposer_provider,
                },
            )

        # Update iteration counter
        increment_iteration(archive_dir)

        # Report Pareto frontier
        frontier = get_pareto_frontier(archive_dir)
        print(f"\n[Pareto frontier] {len(frontier)} harness(es):")
        for c in frontier:
            print(f"  {c.id} {c.name}: acc={c.scores.get('accuracy',0):.3f}  cost={c.scores.get('context_tokens_avg',0):.1f}")
        print()

    print("\n[Meta-Harness] Search complete!")
    _print_final_summary(archive_dir)
    return {"archive_dir": str(archive_dir), "final_iteration": iterations}


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------


def _load_task(name: str, config: dict) -> Task:
    if name == "classification":
        from tasks.classification.task import ClassificationTask
        return ClassificationTask(**config)
    raise ValueError(f"Unknown task: {name}")


def _load_model(config: dict) -> ModelProvider | None:
    provider = config.get("provider", "mock")
    if provider == "mock":
        return None

    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get(config.get("api_key_env", "OPENAI_API_KEY")))
        model_name = config.get("name", "gpt-4o")

        class OpenAIModel(ModelProvider):
            def complete(self, prompt: str, **kwargs) -> str:
                resp = client.chat.completions.create(model=model_name, messages=[{"role": "user", "content": prompt}])
                return resp.choices[0].message.content

        return OpenAIModel()

    raise ValueError(f"Unknown model provider: {provider}")


# ---------------------------------------------------------------------------
# Task brief builder
# ---------------------------------------------------------------------------


def _build_task_brief(task: Task) -> str:
    train = task.get_train_examples(k=10)
    test = task.get_test_examples()
    examples_str = "\n".join([
        f'  - text: "{e.text[:60]}..." label: {e.label}'
        for e in (train[:5])
    ])
    return f"""Task: {task.name}
- Training examples ({len(task.get_train_examples(0))} total): {len(task.get_train_examples(0))}
- Test examples: {len(test)}
- Labels: {sorted(set(e.label for e in test))}
Sample training examples:
  {examples_str}
"""


def _get_harness_interface() -> str:
    return '''class Harness:
    def reset(self):        # Called before each task instance (stateless reset)
    def build(self, text: str, label: str | None) -> str:
        # Build the prompt. If label is None, this is an inference call.
    def score(self, output: str, label: str) -> float:
        # Return 1.0 if output is correct, 0.0 otherwise.
'''


# ---------------------------------------------------------------------------
# Proposer dispatchers
# ---------------------------------------------------------------------------


def _propose_with_claude(
    archive_dir: Path,
    task_brief: str,
    harness_iface: str,
    iteration: int,
    n_candidates: int,
) -> list[dict]:
    """Propose using Claude Code CLI."""
    prompt = f"""You are Meta-Harness. Your job is to improve LLM harnesses.

## Archive state
{get_proposer_context(archive_dir)}

## Task brief
{task_brief}

## Harness interface
{harness_iface}

## Your goal
Propose {n_candidates} new harness(es) that improve accuracy while managing context cost.
Read prior candidates with grep/cat. Then write your improved harness to:
  archive/candidates/cXXX/harness.py

## Instructions
1. First grep for patterns in prior harnesses (e.g. 'def build', 'examples', 'retrieval')
2. Look at the scores.json to understand what worked
3. Look at trace.json for error patterns
4. Design a harness with a new strategy
5. Write it to a new directory archive/candidates/cXXX/harness.py

After writing each harness, output:
{{"name": "HarnessClassName", "reasoning": "why this approach"}}
"""
    output = _run_claude_code(prompt, output_dir=archive_dir.parent)
    return _parse_claude_output(output)


def _propose_with_local(
    archive_dir: Path,
    task_brief: str,
    harness_iface: str,
    iteration: int,
    n_candidates: int,
    proposer_cfg: dict,
) -> list[dict]:
    """Propose using a local/remote LLM API."""
    from .proposer import _run_local_llm

    model = proposer_cfg.get("model", "openai/gpt-4o")
    api_key_env = proposer_cfg.get("api_key_env", "OPENAI_API_KEY")
    import os
    api_key = os.environ.get(api_key_env, "")

    prompt = f"""You are Meta-Harness. Propose {n_candidates} improved harness(es) for this task.

Archive:
{get_proposer_context(archive_dir)}

Task:
{task_brief}

Harness interface:
{harness_iface}

Read the archive, then output JSON array of candidates:
[{{"name": "HarnessName", "source_code": "...", "reasoning": "..."}}]
"""
    output = _run_local_llm(prompt, model=model, api_key=api_key)
    return _parse_llm_output(output)


def _parse_claude_output(output: str) -> list[dict]:
    """Extract JSON blocks from Claude Code output."""
    import json, re
    results = []
    for match in re.findall(r'\{[^{}]*"name"[^{}]*\}', output, re.DOTALL):
        try:
            results.append(json.loads(match))
        except Exception:
            pass
    return results


def _parse_llm_output(output: str) -> list[dict]:
    """Extract JSON from LLM output."""
    import json, re
    # Try to find JSON array
    match = re.search(r'\[[\s\S]*\]', output)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    # Try single object
    match = re.search(r'\{[\s\S]*\}', output)
    if match:
        try:
            return [json.loads(match.group())]
        except Exception:
            pass
    return [{"name": "unknown", "source_code": output, "reasoning": "parse error"}]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _next_cid(archive_dir: Path) -> str:
    """Generate next candidate ID."""
    cdir = archive_dir / "candidates"
    if not cdir.exists():
        return "c001"
    ids = []
    for d in cdir.iterdir():
        if d.is_dir():
            try:
                ids.append(int(d.name[1:]))
            except ValueError:
                pass
    return f"c{max(ids or [0]) + 1:03d}"


def _print_final_summary(archive_dir: Path) -> None:
    frontier = get_pareto_frontier(archive_dir)
    all_candidates = get_all_candidates(archive_dir)

    print(f"\nTotal candidates evaluated: {len(all_candidates)}")
    print(f"\nPareto frontier ({len(frontier)} harnesses):")
    print(f"{'ID':<8} {'Name':<30} {'Accuracy':<12} {'Cost (ctx tokens)':<20}")
    print("-" * 75)
    for c in sorted(frontier, key=lambda x: -x.scores.get("accuracy", 0)):
        print(f"{c.id:<8} {c.name:<30} {c.scores.get('accuracy', 0):<12.3f} {c.scores.get('context_tokens_avg', 0):<20.1f}")

    best = max(all_candidates, key=lambda c: c.scores.get("accuracy", 0), default=None)
    if best:
        print(f"\nBest accuracy: {best.name} ({best.id}) → {best.scores.get('accuracy', 0):.3f}")

        # Show top 3
        top3 = sorted(all_candidates, key=lambda c: -c.scores.get("accuracy", 0))[:3]
        print("\nTop 3 by accuracy:")
        for c in top3:
            print(f"  {c.id} {c.name}: {c.scores.get('accuracy', 0):.3f} (cost={c.scores.get('context_tokens_avg', 0):.1f})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Meta-Harness: end-to-end optimization of LLM harnesses")
    parser.add_argument("--config", "-c", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--iterations", "-n", type=int, default=None, help="Override iteration count")
    parser.add_argument("--mock", action="store_true", help="Use mock LLM (no API key needed)")
    parser.add_argument("--dry-run", action="store_true", help="Propose only, don't evaluate")
    parser.add_argument("--max-examples", type=int, default=None, help="Limit test set size (for fast iteration)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    # Resolve base dir for relative paths
    config["_base_dir"] = str(Path(args.config).parent.resolve())

    iterations = args.iterations or config["search"]["iterations"]

    result = run_search(
        config=config,
        iterations=iterations,
        mock=args.mock,
        dry_run=args.dry_run,
        max_examples=args.max_examples,
        verbose=args.verbose,
    )
    return result


if __name__ == "__main__":
    main()
