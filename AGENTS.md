# Repository Guidelines

## Project Structure & Module Organization
This repository is intentionally small. `prepare.py` contains the fixed Iris data pipeline, cached dataset generation, plotting helpers, and evaluation utilities. `train.py` is the editable training entry point for model experiments. `README.md` explains the research loop, and `program.md` defines the autonomous workflow. Generated artifacts go to `iris_outputs/`, and cached prepared data lives in `.iris_cache/` unless `IRIS_AUTORESEARCH_CACHE` is set.

## Build, Test, and Development Commands
Use `uv` for environment and command execution:

- `uv sync` installs dependencies from `pyproject.toml` and `uv.lock`.
- `uv run prepare.py` builds or refreshes the cached train/val/test split.
- `uv run prepare.py --force` regenerates the cached dataset from scratch.
- `uv run train.py` runs the training loop and writes plots to `iris_outputs/`.

Run `prepare.py` before `train.py` if `.iris_cache/iris_prepared.npz` is missing.

## Coding Style & Naming Conventions
Target Python 3.10+ and keep the codebase dependency-light. Follow the style already used in `prepare.py` and `train.py`: 4-space indentation, type hints on public functions, `snake_case` for functions and variables, `UPPER_SNAKE_CASE` for experiment constants, and `PascalCase` for classes and dataclasses. Keep `prepare.py` stable; experiment changes should normally stay in `train.py`.

## Testing Guidelines
There is no dedicated `tests/` directory yet. Treat the preparation and training scripts as the current regression path:

- `uv run prepare.py`
- `uv run train.py`

Verify that training completes, prints metrics such as `val_loss`, and rewrites `iris_outputs/training_curves.png` and `iris_outputs/confusion_matrix.png`. When changing data handling, prefer deterministic behavior and preserve the fixed split seeded in `prepare.py`.

## Commit & Pull Request Guidelines
use ssh for communication with github

Recent history uses short, imperative, experiment-focused commit subjects such as `exp7 raise learning rate to 0.16`. Keep commit messages concise and specific to the change. For pull requests, include:

- A brief summary of what changed and why.
- The command(s) you ran for validation.
- Before/after metric notes when training behavior changes.
- Updated plots or screenshots only if they clarify a model or output change.

## Configuration Tips
Avoid committing generated caches, logs, or output images unless the change explicitly depends on them. Use `IRIS_AUTORESEARCH_CACHE=/custom/path uv run prepare.py` when you need the prepared dataset outside the default workspace cache.
