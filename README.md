# Meta-Harness POC

A minimal working proof-of-concept implementing the core insight from
[*Meta-Harness: End-to-End Optimization of Model Harnesses*](https://arxiv.org/abs/2603.28052)
(Lee et al., 2026).

**Core idea:** A coding agent with filesystem access to all prior candidates'
source code, scores, and execution traces can discover better LLM harnesses
than text optimizers that use compressed feedback.

---

## Quick Start

```bash
cd ~/github.com/metaharness-poc

# Test run — mock LLM, no API keys needed
python meta_harness.py --config config.yaml --iterations 3 --mock --max-examples 5

# Dry run — proposer only, no evaluation (fast, safe)
python meta_harness.py --config config.yaml --iterations 3 --mock --dry-run

# Full run — needs OPENAI_API_KEY set
python meta_harness.py --config config.yaml --iterations 20
```

---

## Paper → POC Mapping

| Meta-Harness Paper Concept | POC Implementation |
|---|---|
| Outer-loop search (Section 3) | `meta_harness.py` — main search loop |
| Coding agent proposer (Section 4) | `src/proposer.py` — template / Claude Code / local LLM |
| Filesystem feedback channel (Section 5) | `src/archive.py` — candidates stored as directories |
| Evaluator / sensor (Section 6) | `src/evaluator.py` — runs harness, returns metrics + trace |
| Harness interface (Section 2.2) | `src/task.py:Harness` — `reset()`, `build()`, `score()` |
| Task (Section 2.1) | `tasks/classification/task.py` — 3 datasets |
| Pareto frontier (Section 7) | `src/archive.py:get_pareto_frontier()` — accuracy vs context cost |
| Initial population | `tasks/classification/harnesses/` — 5 seed harnesses |

The POC implements the smallest setting from the paper: single task (text classification),
mock LLM, filesystem feedback channel. Swap config.yaml to scale to real models and more tasks.

---

## Harness Interface

Every harness is a Python class implementing:

```python
class Harness:
    def reset(self):            # Called before each task instance
    def build(self, text, label=None) -> str:   # Build the prompt
    def score(self, output, label) -> float:    # 1.0 = correct, 0.0 = wrong
```

Harnesses control: what context to show the model, how to select few-shot examples,
when to summarize, how to retrieve, etc.

---

## Seed Harness Population (5 strategies)

| File | Strategy |
|---|---|
| `zero_shot.py` | No context |
| `few_shot_random.py` | 3 random examples |
| `few_shot_knn.py` | 3 most similar examples (Jaccard similarity) |
| `chain_of_thought.py` | "Think step by step" |
| `meta_context.py` | ACE-like: running example set + periodic summarization |

---

## Proposer Options

| Provider | Description |
|---|---|
| `template` (default) | Mutation-based proposer. No API keys needed. |
| `claude-code` | Anthropic's Claude Code CLI as the coding agent |
| `local` | OpenAI-compatible API (set `OPENAI_API_KEY`) |

The template proposer cycles through strategies (zero-shot → few-shot → CoT →
meta-context → etc.) and applies them as new candidates. Set in `config.yaml`:

```yaml
proposer:
  provider: claude-code  # or: local, template
  model: opus-4-5
```

---

## After a Run

```bash
# View Pareto frontier
cat archive/pareto_frontier.json

# Inspect a specific candidate
cat archive/candidates/c010/harness.py
cat archive/candidates/c010/scores.json

# See what the proposer saw
grep -n "def build" archive/candidates/*/harness.py
```

---

## Adding a New Task

1. Create `tasks/your_task/task.py` implementing the `Task` interface
2. Create `tasks/your_task/harnesses/` with seed harness implementations
3. Update `config.yaml`:

```yaml
task: your_task
task_config:
  # your task-specific config
```

The Task interface requires:

```python
class Task:
    name: str
    def get_test_examples(self) -> list[Example]: ...
    def get_train_examples(self, k=0) -> list[Example]: ...
    def run_harness(self, harness, ...) -> EvaluationResult: ...
    def count_tokens(self, text: str) -> int: ...
```

---

## Extending to a Real Model

Set your API key and update `config.yaml`:

```yaml
model:
  provider: openai
  name: gpt-4o
  api_key_env: OPENAI_API_KEY
```

Or add a new provider in `meta_harness.py:_load_model()`.

---

## Key Files

| File | Purpose |
|---|---|
| `SPEC.md` | Full design spec |
| `meta_harness.py` | CLI + main search loop |
| `src/archive.py` | Filesystem candidate store |
| `src/evaluator.py` | Harness → metrics + trace |
| `src/proposer.py` | Proposer implementations |
| `config.yaml` | All configuration |
| `tasks/classification/task.py` | Text classification task |
| `tasks/classification/harnesses/*.py` | Initial harness population |

---

## What to Look For (after a run)

```bash
# 1. Did the search improve accuracy?
cat archive/pareto_frontier.json

# 2. How many candidates were evaluated vs. seed best?
grep -r '"accuracy"' archive/candidates/*/scores.json | sort -t: -k3 -r | head -10

# 3. What did the proposer actually generate? (compare to seeds)
diff tasks/classification/harnesses/zero_shot.py archive/candidates/c001/../harness.py

# 4. Was the mock LLM being reasonable? (check a trace)
cat archive/candidates/c003/trace.json | python -m json.tool | grep -A5 '"prompt"'

# 5. How does context cost correlate with accuracy?
python -c "
import json
from pathlib import Path
for d in sorted(Path('archive/candidates').iterdir()):
    if (d/'scores.json').exists():
        s = json.load(open(d/'scores.json'))
        print(f\"{d.name}: acc={s['accuracy']:.3f}  cost={s['context_tokens_avg']:.1f}\")
"
```

**Signs the search is working well:**
- Pareto frontier grows (more candidates surviving the cost-accuracy tradeoff over iterations)
- Discovered harnesses have lower cost than seeds at same/better accuracy
- Template proposer cycles through meaningfully different strategies (check `proposer_version` in trace.json)

**Signs something is wrong:**
- All candidates get identical scores (harness not actually changing behavior)
- `context_tokens_avg` stays flat (proposer not actually reading archive)
