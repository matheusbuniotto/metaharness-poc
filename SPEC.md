# Meta-Harness POC — SPEC

## 1. Concept & Vision

A minimal working proof-of-concept that replicates the core Meta-Harness insight:
**a coding agent with filesystem access to all prior candidates' source code, scores, and execution traces can discover better LLM harnesses than text optimizers that use compressed feedback.**

This is a learning project first, an evaluation system second. It should be clean enough to read in 30 minutes and demonstrate the full Meta-Harness loop end-to-end.

---

## 2. Problem Being Solved

Optimizing the "harness" (wrapper code) around a fixed LLM — what context to build, how to retrieve, when to reset state — is done by hand. The POC shows that an outer-loop search system can automate this, using a coding agent that inspects prior candidates through a filesystem rather than through a compressed prompt.

---

## 3. Architecture

```
meta_harness.py (outer search loop)
├── proposer.py       — coding agent that reads/writes the archive filesystem
├── archive.py        — filesystem-backed candidate store
├── evaluator.py      — runs a harness against a task and returns scores
├── tasks/            — task definitions (text classification in POC)
│   └── classification/
│       └── harness.py   — initial population (5 seed harnesses)
└── runs/             — auto-created output directory per search run
```

**Search loop per iteration:**
1. Proposer reads the archive filesystem (all prior candidates, scores, traces)
2. Proposer writes a new harness candidate to a new directory
3. Evaluator runs the candidate harness against the task
4. All logs (source code, traces, scores) stored to the archive filesystem
5. Repeat

---

## 4. Task: Online Text Classification

A simplified version of the paper's setting:
- Fixed LLM (configurable, default: mock for POC)
- Tasks: sequence classification (sentiment, topic, spam — 3 datasets)
- A "harness" controls: prompt construction, few-shot example selection, memory of prior examples
- Metric: accuracy on held-out test set

### Harness Interface

Every harness is a Python file with:
```python
class Harness:
    def reset(self):        # Called before each task instance
    def build(self, text: str, label: str | None) -> str:  # Build context
    def score(self, output: str, label: str) -> float:     # Score a response
```

### Seed Harness Population

| Name | Strategy |
|---|---|
| `zero_shot` | No context. Just the input text + label request. |
| `few_shot_random` | 3 random labeled examples from training set |
| `few_shot_knn` | 3 most similar examples via BM25 (text similarity) |
| `chain_of_thought` | Adds "think step by step" to prompt |
| `meta_context` | ACE-like: maintains running list of seen examples, summarizes periodically |

---

## 5. Proposer

The proposer is an **agentic coding system** with:
- Read access to the entire archive filesystem (all prior candidates + scores + traces)
- Write access to create new harness files
- Guided by a domain-specific system prompt that describes the interface and search goal
- Uses `grep` and `cat` to selectively inspect prior candidates (not a monolithic context)

### Proposer Implementation

- **Default:** Claude Code (Opus 4) via `claude-code --print` with a prompt describing the filesystem interface
- **Fallback:** Local LLM (via OpenRouter or direct API) if Claude Code is unavailable
- **Config:** `proposer: claude-code` or `proposer: local` in `config.yaml`

The proposer reads prior harness source, execution traces, and scores via filesystem operations. It does NOT receive them as a pre-assembled prompt — it queries the filesystem the same way a developer would.

---

## 6. Evaluator

```
evaluate(harness_path, task) → {
    "accuracy": float,
    "f1": float,
    "context_tokens_avg": float,
    "trace": {...}   # full execution log
}
```

The evaluator:
- Loads the harness class from the candidate file
- Runs it against the full task test set
- Collects execution trace (prompts, outputs, per-example scores)
- Returns metrics + the trace for archival

---

## 7. Archive Filesystem

```
archive/
  candidates/
    c001_zero_shot/
      harness.py       # source code
      scores.json      # accuracy, f1, context_tokens
      trace.json       # per-example execution log
    c002_few_shot_random/
      ...
  pareto_frontier.json  # current best harnesses
  search_state.json     # iteration count, population size
```

The proposer reads from this filesystem directly. No database, no vector store — just files.

---

## 8. Search Configuration

```yaml
task: classification
task_config:
  datasets: [sentiment, topic, spam]
  test_size: 0.2
  seed: 42

model:
  provider: mock  # or openai, anthropic
  name: gpt-4o-mini

proposer:
  provider: claude-code  # or local
  model: opus-4-5

search:
  iterations: 20
  candidates_per_iteration: 2
  max_context_tokens: 500000
  population_init: tasks/classification/harnesses/
```

---

## 9. Key Design Decisions

1. **Filesystem, not database.** The archive is just files. Proposer uses `grep`/`cat` to inspect — same as a developer reading a codebase.

2. **Mock LLM by default.** The POC ships with a mock LLM so it runs without API keys. Swap in a real model via config.

3. **Single task, simple harness interface.** Text classification is the "MNIST" of Meta-Harness — the paper's smallest setting. The harness interface is simple enough to implement in one file.

4. **Proposer fallback chain.** Try Claude Code first, fall back to local LLM. This makes the POC portable.

5. **No human gates in POC.** The full Meta-Harness paper doesn't use them either. This is a search system, not a review system. Human gates can be added as a wrapper.

---

## 10. Running It

```bash
# Full run (requires Claude Code or API keys)
python meta_harness.py --config config.yaml --iterations 20

# Quick test run (mock LLM, 3 iterations)
python meta_harness.py --config config.yaml --iterations 3 --mock

# Inspect the archive after a run
cat archive/candidates/c010_best_harness/scores.json
```

---

## 11. What to Look For After Running

1. Does the proposer actually read prior candidates? (check `archive/candidates/cNNN*/trace.json`)
2. Does accuracy improve over iterations? (check `pareto_frontier.json`)
3. Do discovered harnesses look qualitatively different from seed harnesses?
4. How many files does the proposer read per iteration? (from trace metadata)
