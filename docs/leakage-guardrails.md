# Leakage Guardrails

From the original notebook's collaboration protocol and leakage guardrails.

## Collaboration rules

1. One driver at a time on shared files.
2. Self-contained function definitions, one responsibility per function
   (`src/har/` modules).
3. Split ownership by phase: Steps 4-8 (`eda.py`, `preprocessing.py`, `models.py`,
   `training.py`, `evaluation.py`) are independent of each other once the data
   module is in place, matching the original Phase 1-4 / 5-7 ownership split.

## Leakage guardrails

* No `train_test_split` anywhere in `src/` (checked by
  `tests/test_leakage_guardrails.py::test_no_train_test_split_in_src`).
* Train/val/test subject ID sets are pairwise disjoint, asserted by
  `data.assert_no_leakage` every time `data.prepare_data()` runs.
* Scalers and all learned preprocessing (the MLP's optional `StandardScaler`, the
  CNN's per-channel mean/std) are fitted on the train split only
  (`preprocessing.preprocess_mlp`, `preprocessing.preprocess_cnn`).
* The official test partition is unread until evaluation —
  `evaluation.py` is the only module that references `y_test` for anything beyond
  caching it (checked by
  `tests/test_leakage_guardrails.py::test_only_evaluation_and_cache_passthrough_reference_y_test`).
* `splits.json` is committed, read rather than regenerated
  (`data.load_or_create_splits`), identical for every run.
* No augmentation is generated before splitting (none is used at all).

The PCA figure's subject-colored panel (`eda.plot_pca`) is the visual evidence for
why this matters: subjects cluster visibly in feature space, so a window-level
(rather than subject-level) split would leak a subject's "signature" between train
and test.
