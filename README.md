# Human Activity Recognition System

A deep-learning comparison of two models for recognizing six human activities
(walking, walking upstairs, walking downstairs, sitting, standing, laying) from
smartphone accelerometer/gyroscope signals: a multilayer perceptron (MLP) over 561
hand-engineered features, and a 1D convolutional network (CNN) over raw
`(128, 9)` inertial-signal windows. Originally developed in a Colab notebook; this
repo is the refactored package version — all modeling logic (data loading, splits,
preprocessing, architectures, training, evaluation) is unchanged, just moved out of
notebook cells into `src/har/`.

## Results

| Metric | MLP (Engineered Features) | 1D CNN (Raw Signals) |
|---|---|---|
| Parameters | 177,542 | 173,254 |
| Test Accuracy | 0.9542 | 0.9209 |
| Test Macro-F1 | 0.9532 | 0.9200 |

This table is from a full local retrain on this machine (not the original Colab
run). See `artifacts/results/comparison.csv` for the generated version and
`docs/equivalence.md` for how these numbers compare to the original notebook run
(close, not identical — expected, given different hardware/library versions).

![Confusion matrices](artifacts/figures/confusion_matrices.png)
![Learning curves](artifacts/figures/learning_curves.png)
![Per-subject generalization](artifacts/figures/per_subject_generalization.png)

The CNN has the better validation accuracy (96.3% vs. 95.8%) but the worse test
score, mainly losing on SITTING (recall 0.65) vs. STANDING (precision 0.75) — see
`docs/equivalence.md` for the full per-class breakdown.

## Quickstart

```bash
pip install -e .
python scripts/run_pipeline.py              # full pipeline: download -> splits -> eda -> preprocess -> train -> evaluate
python scripts/run_pipeline.py --stages eval # fast path: re-evaluate the saved models, no retraining
```

`pip install -e .[dev]` additionally installs `pytest` to run `tests/`.

## Repo layout

```
.
├── README.md
├── pyproject.toml
├── LICENSE
├── src/har/
│   ├── config.py          # paths + training constants
│   ├── data.py             # download, load, cache, verify, split, leakage checks
│   ├── environment.py      # records library versions/platform per run
│   ├── eda.py               # exploratory figures
│   ├── preprocessing.py    # MLP scaler + CNN per-channel standardization
│   ├── models.py            # MLP and 1D CNN architectures
│   ├── training.py          # shared training loop, callbacks, experiment log
│   └── evaluation.py        # test-set metrics, figures, comparison table
├── scripts/
│   └── run_pipeline.py     # CLI entry point (see Quickstart)
├── notebooks/
│   ├── har_main.ipynb      # slimmed presentation notebook calling the package
│   └── original/            # original Colab notebook, kept for provenance
├── tests/                  # pytest unit tests + static leakage-guardrail checks
├── artifacts/
│   ├── figures/            # committed PNGs (dpi=150)
│   └── results/            # committed models (*.keras), histories, csvs, splits.json
├── data/                   # gitignored; populated by the download step
└── docs/
    ├── methodology.md
    ├── leakage-guardrails.md
    ├── deliverable-mapping.md
    ├── model_summaries.md
    └── equivalence.md
```

## Data

* **Source:** UCI Machine Learning Repository, "Human Activity Recognition Using
  Smartphones" dataset (ID 240), DOI [10.24432/C54S4K](https://doi.org/10.24432/C54S4K).
* **Download URL** (see `har.data.URL`):
  https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
* 30 subjects, 10,299 windows total (7,352 train-partition + 2,947 test-partition),
  6 activity classes, 9 raw inertial-signal channels per 128-timestep window, 561
  pre-engineered features per window.
* Not committed to the repo. `har.data.download_dataset` fetches and unzips it into
  `data/raw/` on first run (idempotent — a no-op if already present); parsed arrays
  are then cached to `data/interim/uci_har.npz`.

## Methodology (brief)

* **Splits** are subject-level, not window-level: train 16 / val 5 / test 9 subjects
  (5,611 / 1,741 / 2,947 windows). Validation subjects `{8, 11, 21, 26, 29}` are
  frozen and committed in `artifacts/results/splits.json`.
* **Preprocessing:** MLP features are already bounded in `[-1, 1]` (verified, not
  rescaled); CNN signals are standardized per channel using train-only statistics.
* **Architectures:** MLP `561 -> 256 -> 128 -> 6`; CNN two Conv1D blocks with
  global average pooling, `128x9 -> ... -> 6`. See `docs/model_summaries.md`.
* **Training:** identical protocol for both models — Adam (lr 1e-3), batch 64, up
  to 150 epochs, early stopping + LR reduction on validation loss.

Full write-up: `docs/methodology.md`.

## Reproducibility

* `keras.utils.set_random_seed(42)` plus `tf.config.experimental.enable_op_determinism()`
  before building each model.
* `artifacts/results/environment.json` records the exact library versions and
  platform that produced the headline numbers above. The *original* notebook's
  numbers were produced on Colab CPU (`python 3.13.18, tensorflow 2.21.0, keras
  3.13.2, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1`) — see `docs/equivalence.md`
  for both runs side by side. This repo's `pyproject.toml` declares compatible
  ranges rather than pinning to either exact build.
* `artifacts/results/splits.json` is committed, so every run reads the identical
  subject split rather than regenerating it.

## Leakage guardrails

* No `train_test_split` anywhere in `src/` — splitting is always subject-level.
* Train/val/test subject ID sets are asserted pairwise disjoint on every run.
* All learned preprocessing is fit on the training split only.
* The test partition is opened only in `evaluation.py`.

Full list and the tests that check it: `docs/leakage-guardrails.md`.

## Credits

Alexander R. Powell — AI 570, The Pennsylvania State University.

Dataset: Jorge L. Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier
Parra. "Human Activity Recognition Using Smartphones." UCI Machine Learning
Repository, 2013, [10.24432/C54S4K](https://doi.org/10.24432/C54S4K).
