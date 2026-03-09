# API runner design

This document explains how to evolve the current Codex-first repository into a fully automated API-driven research runner.

## Goal

Move from a human-started Codex session to a daemon or scheduled worker that can:

- create research branches
- ask a model for the next experiment
- patch `train.py`
- run training
- parse the result
- keep or discard the commit
- log the outcome
- repeat within explicit cost and time budgets

## Recommended architecture

Use one small orchestrator process with these responsibilities:

1. Read repository state.
2. Read the current best metric from `results.tsv`.
3. Build a prompt from:
   - `README.md`
   - `program.md`
   - `prepare.py`
   - current `train.py`
   - recent rows from `results.tsv`
4. Ask the model for one experiment only.
5. Apply the patch to `train.py`.
6. Commit the change.
7. Run `uv run train.py > run.log 2>&1`.
8. Parse the summary lines from `run.log`.
9. Append the result to `results.tsv`.
10. Keep or revert the commit based on `val_loss`.
11. Repeat until a stop condition is reached.

## Suggested process model

Run one controller per repository worktree.

- Controller:
  owns the loop, budget tracking, retries, and git decisions.
- Model call:
  proposes the next change and optionally explains the hypothesis.
- Local executor:
  runs shell commands and training.

For multiple concurrent workers, use one git worktree per worker and merge only validated improvements back into the main research branch.

## Minimal implementation outline

### 1. State store

Track:

- active branch
- best `val_loss`
- experiment count
- token budget
- wall-clock budget
- consecutive crash count

This can live in a small JSON file such as `runner_state.json`.

### 2. Model interface

Your runner should not let the model free-form edit the whole repo. Give it a narrow contract:

- input:
  current `train.py`, fixed files, recent experiment history
- output:
  either a unified diff for `train.py` or a full replacement body for `train.py`

Reject outputs that try to change files other than `train.py`.

### 3. Execution layer

Use subprocess calls for:

- `git status --short`
- `git rev-parse --short HEAD`
- `git add train.py`
- `git commit -m "..."`
- `uv run train.py > run.log 2>&1`
- `grep "^val_loss:\\|^peak_memory_mb:" run.log`

Timeout the training process at roughly 2x the configured time budget.

### 4. Decision policy

After each run:

- if summary lines are missing, mark as `crash`
- if `val_loss` improved, mark as `keep`
- otherwise mark as `discard` and revert to the previous commit

Keep the policy deterministic in code, not in the model prompt.

## Model choices

### Best first upgrade path

Use a strong coding model first, then optimize cost later.

- strong model:
  good for debugging, refactors, and nontrivial experiments
- cheap model:
  good for brainstorming experiment candidates or ranking ideas before asking the stronger model to write code

### Cheap-model pattern

A cost-aware architecture can use two stages:

1. cheap model proposes 3 to 5 experiment ideas
2. controller selects one
3. stronger coding model writes the actual `train.py` patch

This is usually safer than letting the cheapest model directly control the code loop.

## Safety rules

Hard-code these into the runner:

- only `train.py` may be edited
- `prepare.py` is read-only
- do not install new dependencies
- do not commit `results.tsv`
- revert discarded runs automatically
- stop after repeated crashes
- stop when the token or money budget is exhausted

## Good next step

When you are ready to build the runner, create a separate `runner.py` that:

- reads local files
- calls the chosen model API
- writes `train.py`
- executes the run
- updates `results.tsv`
- loops with explicit budgets

That keeps the current Codex-first workflow intact while adding a reliable unattended mode later.
