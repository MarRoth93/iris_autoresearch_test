# iris autoresearch test

This repository is an Iris-classification adaptation of Karpathy's `autoresearch` pattern. The setup is intentionally small: one fixed `prepare.py`, one editable `train.py`, and one `program.md` that tells Codex how to run the experiment loop.

## How it works

- `prepare.py` handles the fixed dataset split, scaling, plotting helpers, evaluation helpers, and run constants.
- `train.py` contains the baseline neural network and is the only file the autonomous agent is supposed to edit.
- `program.md` tells Codex how to create a research branch, run experiments, log results, and keep or discard changes.

The decision metric is `val_loss`. Lower is better.

## Quick start

```bash
git checkout master
uv sync
uv run prepare.py
uv run train.py
```

The training script saves:

- `iris_outputs/training_curves.png`
- `iris_outputs/confusion_matrix.png`

The prepared dataset cache lives in `.iris_cache/` by default. You can override that location with `IRIS_AUTORESEARCH_CACHE`.

## Running Codex first

The intended first workflow is local Codex or Codex cloud operating against this repository, not a custom API daemon yet.

Typical setup:

```bash
git checkout -b autoresearch/<tag>
uv run prepare.py
```

Then point Codex at `program.md` with a prompt like:

```text
Read README.md and program.md, do the setup for a new Iris autoresearch run, then start the baseline experiment.
```

## Future API runner

The later API-based version is documented in [API_RUNNER.md](/home/marco/Marco/kaparthy_test/API_RUNNER.md).
