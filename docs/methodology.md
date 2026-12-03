# Methodology

Adapted from the original notebook's phase-by-phase plan (cells 4, 6, 10, 12, 24, 30,
35, 41), lightly cleaned of Colab/Drive-specific operational notes now that the
project runs as a local package rather than a Colab notebook.

## Phase 1 — Environment

Dependencies are declared in `pyproject.toml` with compatible version ranges
(`tensorflow>=2.16`, etc.), not pinned to the exact Colab build that produced the
original results. `environment.py`'s `capture_environment` records the exact
versions and platform a given run actually used, in `artifacts/results/environment.json`,
so results stay interpretable without pinning. CPU is sufficient for both models
(10,299 windows, <1M params); a GPU meaningfully helps only the CNN's training time.

## Phase 2 — Data acquisition

* **Source:** UCI ML Repository, dataset 240, DOI 10.24432/C54S4K.
* **URL:** https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip

The outer zip contains a nested `UCI HAR Dataset.zip` — unzipped twice by
`data.download_dataset`. The download is idempotent: it's a no-op once
`data/raw/UCI HAR Dataset/` exists. Parsed arrays are cached once as a single
`.npz` in `data/interim/` (`data.load_dataset`); later runs load from cache instead
of reparsing nine inertial-signal text files per partition.

**Verification assertions** (`data.verify`):
* `X_train` (7352, 561), `X_test` (2947, 561) → 10,299 windows total.
* Each inertial file (7352, 128) / (2947, 128); nine stacked → `(N, 128, 9)`.
* Labels integers 1-6; remapped to 0-5 once, in `load_partition`.
* `subject_train` 21 unique IDs, `subject_test` 9, sets disjoint.
* Official subject IDs verified, not assumed: train
  `{1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30}`,
  test `{2, 4, 9, 10, 12, 13, 18, 20, 24}`.
* No NaNs; engineered features within `[-1, 1]`.
* Channel order for the 9-channel tensor fixed as a module-level constant (`SIGNALS`).

*Known gotcha:* `features.txt` has duplicate names (the `bandsEnergy` blocks repeat).
`X_*.txt` is loaded with `header=None` and whitespace delimiter; the feature names
are not used for anything beyond interpretation.

## Phase 3 — Splits (highest-risk step)

**Rule:** every split boundary is a participant boundary. No window-level shuffling
before splitting, ever.

* **Test** = official test partition, untouched, opened once (in `evaluation.py`).
* **Validation** = complete participants held out of the official training partition.
* **Train** = remaining training participants.

**Holdout:** 5 of the 21 training subjects (~24%) — `{8, 11, 21, 26, 29}` — checked by
`data.check_holdout` to confirm each has all six classes and that train/val class
distributions land within a few percent. Frozen as `VAL_SUBJECTS` in `data.py` and
reused unchanged across both models and every run. `artifacts/results/splits.json`
is committed; `data.load_or_create_splits` reads it when present rather than
regenerating it, so every run uses the identical split.

## Phase 4 — EDA

Each figure earns a sentence in the write-up. All five are saved to
`artifacts/figures/` as PNG at `dpi=150` (`eda.run_eda`):

1. Class distribution overall and per partition (`LAYING`/`STANDING` largest,
   `WALKING_DOWNSTAIRS` smallest).
2. Windows per subject — motivates subject-level splitting.
3. Raw signal traces, one window per activity — motivates the CNN.
4. Sitting vs. standing on a stationary channel — sets up the expected confusion.
5. PCA of the 561 features, colored by class, then by subject. The subject coloring
   is the point: visible subject clustering is direct evidence for the leakage
   argument (see `docs/leakage-guardrails.md`).

## Phase 5 — Preprocessing

Both pipelines fitted on training participants only, applied unchanged to
validation and test (`preprocessing.py`):

* **MLP input:** 561 features ship normalized to `[-1, 1]`; verified and used as
  provided (a `StandardScaler` branch exists but doesn't fire on this data — see
  `preprocess_mlp`). Any scaler used is fitted on train only.
* **CNN input:** `(N, 128, 9)` stacked inertial signals, standardized per channel:
  mean/std over the train split across samples and time steps → shape `(1, 1, 9)`,
  applied to all partitions (`preprocess_cnn`). Never per window — that would erase
  the amplitude gap between stationary and dynamic activities.
* **Labels:** integer-encoded 0-5, used with `sparse_categorical_crossentropy`.
* **Augmentation:** none.

## Phase 6 — Models

Both end in a 6-unit softmax (`models.py`).

### MLP (561 engineered features)
`Input(561) -> Dense(256, relu) -> Dropout(0.4) -> Dense(128, relu) -> Dropout(0.3) -> Dense(6, softmax)`
— ~178K params.

### 1D CNN (128 x 9 raw windows)
`Input(128, 9) -> Conv1D(64, k=7, relu, padding='same') -> Conv1D(64, k=7, relu) -> MaxPool1D(2) -> Dropout(0.3) -> Conv1D(128, k=5, relu) -> Conv1D(128, k=5, relu) -> GlobalAveragePooling1D() -> Dropout(0.4) -> Dense(128, relu) -> Dropout(0.4) -> Dense(6, softmax)`
— two conv blocks, global average pooling to keep parameters low with only 16
training subjects. At 50 Hz, kernel size 7 spans 140 ms and kernel size 5 spans
100 ms.

See `docs/model_summaries.md` for the full layer-by-layer `model.summary()` output
(deliverable 6.1).

## Phase 7 — Training protocol

Identical for both models so the comparison is fair (`training.py`):

* Sparse categorical cross-entropy; Adam, lr 1e-3; batch 64; up to 150 epochs.
* `EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)`
* `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-5)`
* `keras.utils.set_random_seed(42)` plus `tf.config.experimental.enable_op_determinism()`
  before building each model.
* No class weighting.
* Every run's configuration, validation accuracy, and macro-F1 is appended to
  `artifacts/results/experiments.csv` (`training.log_experiment`).

## Phase 8 — Evaluation

Test set opened once, after both models are final (`evaluation.py`). Per model:
* Test accuracy and macro-F1 (primary).
* Per-class precision/recall/F1.
* Row-normalized confusion matrix with activity names.
* Loss/accuracy learning curves.
* Parameter count, wall-clock training time.

**Comparison artifacts:**
* Side-by-side results table → `artifacts/results/comparison.csv`.
* Paired error analysis: windows one model gets right and the other wrong.
* Per-subject test accuracy, showing spread across held-out people.

See `docs/equivalence.md` for the proof that the package reproduces these numbers
exactly against the original notebook run.
