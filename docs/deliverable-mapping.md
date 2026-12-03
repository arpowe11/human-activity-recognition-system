# Deliverable Mapping

| Deliverable | Source |
|---|---|
| 5. Data Description | `data.verify` output + `artifacts/results/splits.json` |
| 6.1 Model Architectures | `docs/model_summaries.md` (`model.summary()` for both) |
| 6.2 Training and Validation | `artifacts/results/experiments.csv` + `artifacts/figures/learning_curves.png` |
| 6.3 Evaluation | Classification reports (`evaluation.print_reports`), `artifacts/figures/confusion_matrices.png`, `artifacts/results/comparison.csv` |
| 6.4 Tools | `artifacts/results/environment.json` |
| 7. Expected Results | Paired error analysis (`evaluation.paired_error_analysis`) + `artifacts/figures/per_subject_generalization.png` |
| 10. Data Leakage | `docs/leakage-guardrails.md` + assertion outputs (`assert_no_leakage`, `check_holdout`) + `tests/test_leakage_guardrails.py` |
