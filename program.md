# iris autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To start a new research run, work with the human to:

1. Agree on a run tag, preferably based on today's date, for example `mar9`.
2. Create a dedicated branch from current `main`:
   `git checkout -b autoresearch/<tag>`
3. Read the in-scope files:
   - `README.md`
   - `prepare.py` — fixed data prep, cached split, plotting, evaluation helpers. Do not modify.
   - `train.py` — the only file you modify.
4. Verify the prepared dataset exists in `.iris_cache/iris_prepared.npz` unless `IRIS_AUTORESEARCH_CACHE` overrides it.
   If it does not exist, tell the human to run `uv run prepare.py`.
5. Initialize `results.tsv` with only the header row. Do not commit it.
6. Confirm the setup looks good and begin.

## Experimentation

Every experiment uses the fixed time budget from `prepare.py`. Launch runs with:

`uv run train.py`

What you can do:
- Modify only `train.py`.
- Change architecture, width, learning rate, regularization, activation functions, initialization, and training-loop details.

What you cannot do:
- Do not modify `prepare.py`.
- Do not add dependencies.
- Do not change the evaluation contract. The main target metric is `val_loss`, and lower is better.

Secondary metrics:
- `val_accuracy` and `test_accuracy` are helpful diagnostics.
- `peak_memory_mb` is a soft constraint.

Simplicity criterion:
- Prefer simpler changes when gains are tiny.
- Keep simplifications that preserve or improve `val_loss`.

The first run:
- Establish the baseline before trying new ideas.

**Exploration diversity**: Don't just tweak hyperparameters. Alternate between categories: architecture (depth, width, attention), optimization (LR, batch size, schedules), regularization, and simplification (removing components). If your last 3 experiments were all in the same category, try a different one.

## Output format

At the end of each run, `train.py` prints a summary like:

```text
---
val_loss:         0.123456
val_accuracy:     0.966667
test_accuracy:    0.933333
training_seconds: 15.0
total_seconds:    15.1
peak_memory_mb:   123.4
num_steps:        12345
num_params:       99
hidden_size:      12
```

Extract the decision metric with:

```bash
grep "^val_loss:\|^peak_memory_mb:" run.log
```

## Logging results

Record every experiment in `results.tsv` using tabs, not commas:

```text
commit	val_loss	memory_mb	status	description
```

Columns:
1. short git commit hash
2. validation loss, or `0.000000` for crashes
3. peak memory in MB, or `0.0` for crashes
4. `keep`, `discard`, or `crash`
5. short description of the experiment

Example:

```text
commit	val_loss	memory_mb	status	description
a1b2c3d	0.161234	101.4	keep	baseline one hidden layer
b2c3d4e	0.149876	102.1	keep	raise hidden size to 16
c3d4e5f	0.163100	101.8	discard	switch to tanh
d4e5f6g	0.000000	0.0	crash	broken gradient update
```

## Loop

run 10 experiments:

1. Check the current branch and commit.
2. Modify `train.py` with one clear experiment.
3. Commit the change.
4. Run `uv run train.py > run.log 2>&1`
5. Read `grep "^val_loss:\|^peak_memory_mb:" run.log`
6. If grep returns nothing, inspect `tail -n 50 run.log`
7. Append a row to `results.tsv`
8. Keep the commit only if `val_loss` improved
9. Otherwise reset back to the previous commit

Timeout:
- If a run exceeds roughly double the configured time budget, stop it and treat it as a failure.

Crashes:
- Fix trivial mistakes and rerun.
- If the idea itself is bad, log a crash, revert, and move on.

Never stop:
- Once setup is complete, do not pause waiting for the human after each run. 
