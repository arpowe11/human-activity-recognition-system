# Equivalence Check: Notebook vs. Package

This confirms the refactored `src/har/` package reproduces the original Colab
notebook's logic and results. Two levels of proof were run (Step 11's "evaluation-only"
and "full retrain" levels), at different times:

1. **Level 1 (evaluation-only, historical):** proved the refactored modules are
   byte/number-identical to the notebook when run against the *original* frozen
   `*_best.keras` checkpoints. No training involved.
2. **Level 2 (full retrain, current):** the whole pipeline was later run end to
   end, including real training, on this machine. This overwrote the checkpoints
   from (1) with newly trained weights. `artifacts/` and the README's results
   table now reflect this Level 2 run, not the original notebook numbers.

The pre-refactor baseline used for Level 1 was snapshotted to `artifacts_baseline/`
(gitignored, since deleted after use) from the files already present in
`artifacts/` at the time, which themselves came from the original Colab run copied
in from the working Drive folder.

## Subject split

Unaffected by either level &mdash; `splits.json` is committed and read, not
regenerated, so it's identical across every run including this one.

| Check | Notebook / `splits.json` | Every run (incl. current) |
|---|---|---|
| Train / val / test subjects | 16 / 5 / 9 | 16 / 5 / 9 (identical `splits.json`) |
| Window counts | train 5611, val 1741, test 2947 | train 5611, val 1741, test 2947 |
| Val subjects | `{8, 11, 21, 26, 29}` | `{8, 11, 21, 26, 29}` |

## Raw shapes

| Check | Expected | Every run |
|---|---|---|
| `X` | `(N, 561)` | train `(7352, 561)` (pre-val-split), test `(2947, 561)` |
| `signals` | `(N, 128, 9)` | train `(7352, 128, 9)`, test `(2947, 128, 9)` |
| Total windows | 10,299 | 10,299 ("all checks passed") |

## Model parameter counts

Architecture is unchanged, so this is identical regardless of which weights are loaded:

| Model | Notebook (`model.summary()`, `docs/model_summaries.md`) | Package |
|---|---|---|
| MLP_Model | 177,542 | 177,542 |
| CNN_1D_Model | 173,254 | 173,254 |

## Level 1: evaluation-only proof (historical)

Ran `python scripts/run_pipeline.py --stages eval` against the original,
untouched `*_best.keras` checkpoints and the preprocessing cache rebuilt by
`preprocessing.preprocess_all`. Every number matched the notebook's stored
outputs exactly:

| Metric | Notebook (original) | Package (Level 1) |
|---|---|---|
| MLP Test Accuracy | 0.9481 | 0.9481 |
| MLP Test Macro-F1 | 0.9472 | 0.9472 |
| CNN Test Accuracy | 0.9240 | 0.9240 |
| CNN Test Macro-F1 | 0.9236 | 0.9236 |
| CNN SITTING recall | 0.70 | 0.70 |
| CNN STANDING precision | 0.77 | 0.77 |
| MLP LAYING precision/recall/F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| Both correct (paired error analysis) | 2646 (89.79%) | 2646 (89.79%) |
| Both incorrect | 76 (2.58%) | 76 (2.58%) |
| MLP only correct | 148 (5.02%) | 148 (5.02%) |
| CNN only correct | 77 (2.61%) | 77 (2.61%) |

The preprocessing cache matched the original array-for-array (`np.allclose`), and
all eight figures in `artifacts/figures/` matched byte-for-byte (`cmp`) at the
time. Training time is the one metric that intentionally reads differently:
`experiments.csv` is an append-only log, the notebook's `comparison.csv` cell read
`.values[0]` (the oldest row), and `evaluation.save_comparison` now reads
`.values[-1]` (the latest row) per the Step 7/8 decision — so Level 1's
`comparison.csv` showed 33.04s (MLP) / 444.12s (CNN) instead of the notebook's
41.0s / 411.51s. This never affected accuracy/F1/params.

## Level 2: full retrain (current state of `artifacts/`)

The full pipeline (`python scripts/run_pipeline.py`, all stages) was later run on
this machine, retraining both models from scratch and overwriting the Level 1
checkpoints. `artifacts/results/environment.json` now reflects this machine
(`python 3.12.16, tensorflow 2.22.0, keras 3.15.1, numpy 2.5.5, pandas 3.1.2,
scikit-learn 1.9.1, macOS-26.6-arm64`) rather than the original Colab environment.
Per the plan's expectation for a full retrain, results are **close to, not
identical to**, the notebook baseline:

| Metric | Notebook (original) | Package (Level 2, current) |
|---|---|---|
| MLP Test Accuracy | 0.9481 | 0.9542 |
| MLP Test Macro-F1 | 0.9472 | 0.9532 |
| CNN Test Accuracy | 0.9240 | 0.9209 |
| CNN Test Macro-F1 | 0.9236 | 0.9200 |
| MLP Training Time (s) | 41.0 | 2.82 |
| CNN Training Time (s) | 411.51 | 21.42 |
| MLP epochs trained (early stopping) | n/a | 24 |
| CNN epochs trained (early stopping) | n/a | 28 |
| CNN SITTING recall | 0.70 | 0.65 |
| CNN STANDING precision | 0.77 | 0.75 |
| MLP LAYING precision/recall/F1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| CNN LAYING precision/recall/F1 | 1.00 / 1.00 / 1.00 | 0.99 / 1.00 / 1.00 |
| Both correct (paired error analysis) | 2646 (89.79%) | 2627 (89.14%) |
| Both incorrect | 76 (2.58%) | 48 (1.63%) |
| MLP only correct | 148 (5.02%) | 185 (6.28%) |
| CNN only correct | 77 (2.61%) | 87 (2.95%) |

The much shorter training times reflect this machine's hardware, not a
methodology change &mdash; the protocol (seed, Adam lr 1e-3, batch 64, early
stopping patience 15) is identical; `EarlyStopping` simply triggered after fewer
epochs here. The MLP came out slightly stronger and the CNN slightly weaker than
the original run, which is expected variance from retraining with different
TF/numpy versions and a different random draw, not a refactor bug — the Level 1
proof above already established that the *code* is equivalent; this just shows
that training itself is close-but-not-bitwise-reproducible across environments,
exactly as the plan anticipated.

## Figures

All eight PNGs in `artifacts/figures/` are from this Level 2 retrain run:
`class_distribution.png`, `windows_per_subject.png`, `raw_signals_per_activity.png`,
`sitting_vs_standing.png`, `pca_clustering.png`, `learning_curves.png`,
`confusion_matrices.png`, `per_subject_generalization.png`.
